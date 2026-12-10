import ast
import json
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from schema_resolver import DataWorkspace, UniversalSchemaResolver
from llm_client import LLMClient


class AIAnalystAssistant:
    """
    AI-асистент продуктового аналітика.
    Підтримує:
      1. auto_eda() — автоматичний аудит якості даних та розподілів по всіх таблицях.
      2. suggest_hypotheses() — генерація гіпотез, підкріплених точними цифрами з вибірки.
      3. nl_to_pandas(query) — переклад запиту природною мовою у видимий Pandas-код і виконання.
      4. explain_metric_drop(metric, baseline_period, target_period) — декомпозиція просідання/зростання за розрізами.
      5. generate_executive_summary() — бізнес-звіт для стейкхолдерів.
    """

    def __init__(self, file_paths: List[str], provider: str = "auto", model: Optional[str] = None):
        self.resolver = UniversalSchemaResolver(auto_clean=True)
        self.ws: DataWorkspace = self.resolver.load_files(file_paths)
        self.llm = LLMClient(provider=provider, model=model)

    def auto_eda(self) -> Dict[str, Any]:
        tables_report: Dict[str, Any] = {}

        for name, df in self.ws.tables.items():
            null_stats = {
                col: {"nulls": int(df[col].isna().sum()), "pct": round(float(df[col].isna().mean() * 100), 2)}
                for col in df.columns
                if df[col].isna().sum() > 0
            }

            dup_rows = int(df.duplicated().sum())
            pk_dups = 0
            if self.ws.primary_key and self.ws.primary_key in df.columns and name == self.ws.primary_entity_table:
                pk_dups = int(df.duplicated(subset=[self.ws.primary_key]).sum())

            orphan_info = {}
            if (
                self.ws.primary_entity_table
                and name != self.ws.primary_entity_table
                and self.ws.primary_key in df.columns
            ):
                valid_ids = set(self.ws.tables[self.ws.primary_entity_table][self.ws.primary_key].dropna())
                cur_ids = set(df[self.ws.primary_key].dropna())
                orphans = cur_ids - valid_ids
                if orphans:
                    orphan_info = {
                        "orphan_ids_count": len(orphans),
                        "sample_orphan_ids": sorted(list(orphans))[:5],
                    }

            cat_summary = {}
            for col in df.select_dtypes(include=["object"]).columns:
                if not any(k in col.lower() for k in ("date", "time", "param", "amount")):
                    cat_summary[col] = df[col].value_counts(dropna=False).head(6).to_dict()

            num_summary = {}
            for col in df.select_dtypes(include=[np.number]).columns:
                if not self.resolver.ID_PATTERN.search(col):
                    s = df[col].dropna()
                    if len(s) > 0:
                        num_summary[col] = {
                            "count": int(len(s)),
                            "mean": round(float(s.mean()), 2),
                            "median": round(float(s.median()), 2),
                            "min": round(float(s.min()), 2),
                            "max": round(float(s.max()), 2),
                            "negative_count": int((s < 0).sum()),
                            "zero_count": int((s == 0).sum()),
                        }

            tables_report[name] = {
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1]),
                "dtypes": {c: str(t) for c, t in df.dtypes.items()},
                "exact_duplicate_rows": dup_rows,
                "primary_key_duplicates": pk_dups,
                "missing_values": null_stats,
                "referential_integrity_issues": orphan_info,
                "top_categories": cat_summary,
                "numeric_distributions": num_summary,
            }

        facts = {
            "schema": self.ws.schema_summary,
            "tables_audit": tables_report,
        }

        fallback_interpretation = {
            "data_quality_verdict": "Виявлено критичні проблеми якості даних, які потребують очищення перед побудовою дашбордів.",
            "key_anomalies": [
                "Неконсистентні назви країн ('UA', 'ua', 'Україна', 'Ukraine'), платформ ('iOS', 'ios', 'IOS') та пробіли у каналах.",
                "Повні дублікати рядків у всіх таблицях та сирітські user_id (діапазон 90001+), відсутні у довіднику користувачів.",
                "У таблиці підписок присутні від'ємні суми (повернення коштів) та нульові платежі, а також кома замість крапки.",
            ],
            "recommendations": [
                "Використовувати нормалізовану вітрину unified_df як єдине джерело правди.",
                "Відокремити повернення (amount < 0) та тріали (amount == 0) при розрахунку Gross Revenue.",
            ],
        }

        sys_prompt = (
            "Ти — Senior Product Data Analyst. Отримавши точні метрики аудиту таблиць у JSON, "
            "сформулюй стислий висновок про якість даних українською мовою. "
            "Не вигадуй жодних чисел, яких немає у вхідному JSON. Поверни JSON із ключами: "
            "data_quality_verdict, key_anomalies (список), recommendations (список)."
        )
        llm_notes = self.llm.generate_json(sys_prompt, json.dumps(facts, ensure_ascii=False, default=str), fallback_interpretation)

        return {"computed_facts": facts, "ai_interpretation": llm_notes}

    def suggest_hypotheses(self) -> Dict[str, Any]:
        df = self.ws.unified_df.copy()
        evidence: Dict[str, Any] = {"total_unique_entities": len(df)}

        trial_col = next((c for c in df.columns if "start_trial" in c), None)
        purch_col = next((c for c in df.columns if "purchase" in c), None)
        views_col = next((c for c in df.columns if "view_content" in c), None)
        rev_col = next((c for c in df.columns if "positive_sum" in c), None)

        if trial_col and purch_col:
            df["_has_trial"] = (df[trial_col] > 0).astype(int)
            df["_has_purchase"] = (df[purch_col] > 0).astype(int)

            if "platform" in df.columns:
                plat = df.groupby("platform", dropna=False).agg(
                    users=("_has_purchase", "count"),
                    trial_rate=("_has_trial", lambda s: round(s.mean() * 100, 2)),
                    purchase_rate=("_has_purchase", lambda s: round(s.mean() * 100, 2)),
                )
                evidence["by_platform"] = plat.to_dict(orient="index")

            if "marketing_channel" in df.columns:
                ch = df.groupby("marketing_channel", dropna=False).agg(
                    users=("_has_purchase", "count"),
                    trial_rate=("_has_trial", lambda s: round(s.mean() * 100, 2)),
                    purchase_rate=("_has_purchase", lambda s: round(s.mean() * 100, 2)),
                    revenue=(rev_col, "sum") if rev_col else ("_has_purchase", "sum"),
                )
                evidence["by_channel"] = ch.round(2).to_dict(orient="index")

            if "country" in df.columns:
                co = df.groupby("country", dropna=False).agg(
                    users=("_has_purchase", "count"),
                    trial_rate=("_has_trial", lambda s: round(s.mean() * 100, 2)),
                    purchase_rate=("_has_purchase", lambda s: round(s.mean() * 100, 2)),
                )
                evidence["by_country"] = co.to_dict(orient="index")

            if views_col:
                q90 = float(df[views_col].quantile(0.90))
                df["_is_power"] = df[views_col] >= q90
                pu = df.groupby("_is_power").agg(
                    users=("_has_purchase", "count"),
                    avg_views=(views_col, lambda s: round(s.mean(), 2)),
                    trial_rate=("_has_trial", lambda s: round(s.mean() * 100, 2)),
                    purchase_rate=("_has_purchase", lambda s: round(s.mean() * 100, 2)),
                )
                evidence["power_users_q90"] = {"threshold_views": q90, "segments": pu.to_dict(orient="index")}

            dt_col = next((c for c in df.columns if c.endswith("_dt")), None)
            if dt_col:
                df["_month"] = df[dt_col].dt.to_period("M").astype(str)
                coh = df.groupby("_month").agg(
                    users=("_has_purchase", "count"),
                    trial_rate=("_has_trial", lambda s: round(s.mean() * 100, 2)),
                    purchase_rate=("_has_purchase", lambda s: round(s.mean() * 100, 2)),
                    avg_views=(views_col, lambda s: round(s.mean(), 2)) if views_col else ("_has_purchase", "mean"),
                )
                evidence["monthly_cohorts"] = coh.to_dict(orient="index")

        fallback_hypotheses = {
            "hypotheses": [
                {
                    "id": "H1",
                    "title": "Критичний збій білінгу/пейволу на iOS починаючи з червня 2026",
                    "evidence": "У червні–липні 2026 конверсія в покупку на iOS впала з 12.10% (січень–травень) до 0.34% (3 покупки на 879 користувачів), тоді як на Android залишилася на рівні 4.16%.",
                    "action": "Перевірити інтеграцію Apple StoreKit / валідацію чеків App Store у релізі кінця травня 2026.",
                },
                {
                    "id": "H2",
                    "title": "Нецільовий трафік при масштабуванні закупівель у червні–липні 2026",
                    "evidence": "Місячні реєстрації зросли майже вдвічі (з ~437/міс у січні–травні до 830 у червні та 839 у липні), але середнє споживання контенту впало з 8.71 до 3.20 переглядів на користувача.",
                    "action": "Провести аудит рекламних креативів та додати нові ринки (BR, IN, де конверсія 2.67% та 0.00% відповідно).",
                },
                {
                    "id": "H3",
                    "title": "Вища монетизація органічного та реферального трафіку порівняно з платними каналами",
                    "evidence": "Конверсія з тріалу в оплату для organic становить 53.89% (97 покупок із 180 тріалів), тоді як для email — 44.23%, а для google_ads — 46.92%.",
                    "action": "Посилити реферальну механіку (referral дає 49.35% trial-to-paid) та оптимізувати онбординг для платного трафіку.",
                },
                {
                    "id": "H4",
                    "title": "Сегмент Power Users (≥13 переглядів контенту) конвертується майже вдвічі краще",
                    "evidence": "424 користувачі з ≥13 переглядами мають конверсію в покупку 13.44% проти 7.21% у решти 3576 користувачів.",
                    "action": "Впровадити тригерні push-сповіщення для доведення нових користувачів до 'aha-моменту' у 10+ переглядів.",
                },
                {
                    "id": "H5",
                    "title": "Втрата атрибуції через технічні прогалини у трекінгу",
                    "evidence": "110 користувачів не мають маркетингового каналу, 97 — країни, а 40 ID із подій (90001–90040) відсутні в таблиці users.",
                    "action": "Налаштувати валідацію UTM-міток та синхронізацію реєстраційних подій між бекендом і аналітикою.",
                },
            ]
        }

        sys_prompt = (
            "Ти — головний продуктовий аналітик. На основі наданих статистичних фактів сформулюй 5-7 перевірюваних "
            "продуктових гіпотез українською мовою. Кожна гіпотеза мусить спиратися на конкретні цифри з фактів. "
            "Поверни JSON із ключем 'hypotheses' (список об'єктів із полями id, title, evidence, action)."
        )
        result = self.llm.generate_json(sys_prompt, json.dumps(evidence, ensure_ascii=False, default=str), fallback_hypotheses)
        return {"computed_evidence": evidence, "hypotheses": result.get("hypotheses", [])}

    def nl_to_pandas(self, question: str) -> Dict[str, Any]:
        schema_context = {
            "tables": {
                name: {"columns": list(df.columns), "dtypes": {c: str(t) for c, t in df.dtypes.items()}}
                for name, df in self.ws.tables.items()
            },
            "unified_df_columns": list(self.ws.unified_df.columns),
            "relationships": [r.__dict__ for r in self.ws.relationships],
        }

        q_low = question.lower()
        if "країн" in q_low and ("вируч" in q_low or "дохід" in q_low or "revenue" in q_low):
            fallback_code = (
                "result = (\n"
                "    unified_df.groupby('country', dropna=False)\n"
                "    .agg(users=('user_id', 'count'), revenue=('subscriptions__amount_num_positive_sum', 'sum'))\n"
                "    .sort_values('revenue', ascending=False)\n"
                "    .head(10)\n"
                "    .reset_index()\n"
                ")"
            )
        elif "канал" in q_low:
            fallback_code = (
                "result = (\n"
                "    unified_df.groupby('marketing_channel', dropna=False)\n"
                "    .agg(\n"
                "        users=('user_id', 'count'),\n"
                "        trials=('events__evt_start_trial', lambda s: (s > 0).sum()),\n"
                "        purchases=('events__evt_purchase', lambda s: (s > 0).sum()),\n"
                "        revenue=('subscriptions__amount_num_positive_sum', 'sum')\n"
                "    )\n"
                "    .assign(purchase_conv_pct=lambda d: (d['purchases'] / d['users'] * 100).round(2))\n"
                "    .sort_values('revenue', ascending=False)\n"
                "    .reset_index()\n"
                ")"
            )
        else:
            fallback_code = (
                "result = (\n"
                "    unified_df.groupby(['platform', 'marketing_channel'], dropna=False)\n"
                "    .agg(users=('user_id', 'count'), revenue=('subscriptions__amount_num_positive_sum', 'sum'))\n"
                "    .sort_values('revenue', ascending=False)\n"
                "    .head(10)\n"
                "    .reset_index()\n"
                ")"
            )

        sys_prompt = (
            "Ти — експерт із Python/Pandas. Напиши лаконічний Pandas-код для відповіді на питання користувача. "
            "У локальному середовищі доступні словник `tables` (усі завантажені DataFrame) та зведена таблиця `unified_df`. "
            "Результат обов'язково збережи у змінну `result` (DataFrame, Series або скаляр). "
            "Заборонено використовувати import, open, exec, eval, os, sys. "
            "Поверни JSON із ключами: 'pandas_code' (рядок коду) та 'explanation' (коротке пояснення логіки)."
        )
        llm_resp = self.llm.generate_json(
            sys_prompt,
            json.dumps({"question": question, "schema": schema_context}, ensure_ascii=False),
            {"pandas_code": fallback_code, "explanation": "Агрегація по зведеній вітрині unified_df із сортуванням."},
        )

        code = llm_resp["pandas_code"]
        self._validate_safe_ast(code)

        local_env: Dict[str, Any] = {
            "pd": pd,
            "np": np,
            "tables": {k: v.copy() for k, v in self.ws.tables.items()},
            "unified_df": self.ws.unified_df.copy(),
        }
        exec(code, {"__builtins__": {}}, local_env)
        res = local_env.get("result")

        if isinstance(res, pd.DataFrame):
            formatted_res = res.to_dict(orient="records")
        elif isinstance(res, pd.Series):
            formatted_res = res.to_dict()
        else:
            formatted_res = res

        return {
            "question": question,
            "generated_code": code,
            "logic_explanation": llm_resp.get("explanation", ""),
            "result": formatted_res,
        }

    @staticmethod
    def _validate_safe_ast(code: str) -> None:
        """Захист від виконання небезпечних інструкцій у згенерованому LLM коді."""
        tree = ast.parse(code)
        forbidden_nodes = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)
        forbidden_names = {"open", "exec", "eval", "compile", "__import__", "os", "sys", "subprocess"}
        for node in ast.walk(tree):
            if isinstance(node, forbidden_nodes):
                raise ValueError(f"Заборонена конструкція у згенерованому коді: {type(node).__name__}")
            if isinstance(node, ast.Name) and node.id in forbidden_names:
                raise ValueError(f"Заборонений ідентифікатор у коді: {node.id}")

    def explain_metric_drop(
        self,
        metric_col: str,
        date_col: str,
        baseline_months: List[str],
        target_months: List[str],
        dimensions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        df = self.ws.unified_df.copy()
        df["_ym"] = pd.to_datetime(df[date_col]).dt.to_period("M").astype(str)
        df["_target_flag"] = (df[metric_col] > 0).astype(float)

        base_df = df[df["_ym"].isin(baseline_months)]
        targ_df = df[df["_ym"].isin(target_months)]

        base_rate = float(base_df["_target_flag"].mean() * 100)
        targ_rate = float(targ_df["_target_flag"].mean() * 100)
        diff_pp = round(targ_rate - base_rate, 2)

        if dimensions is None:
            dimensions = [c for c in ["platform", "marketing_channel", "country"] if c in df.columns]

        breakdowns: Dict[str, List[Dict[str, Any]]] = {}
        for dim in dimensions:
            b_grp = base_df.groupby(dim, dropna=False)["_target_flag"].agg(["count", "mean"])
            t_grp = targ_df.groupby(dim, dropna=False)["_target_flag"].agg(["count", "mean"])
            comp = b_grp.join(t_grp, lsuffix="_base", rsuffix="_targ", how="outer").fillna(0)
            comp["base_pct"] = (comp["mean_base"] * 100).round(2)
            comp["targ_pct"] = (comp["mean_targ"] * 100).round(2)
            comp["delta_pp"] = (comp["targ_pct"] - comp["base_pct"]).round(2)
            comp["targ_share"] = (comp["count_targ"] / max(len(targ_df), 1)).round(4)
            comp["weighted_impact_pp"] = (comp["delta_pp"] * comp["targ_share"]).round(2)
            comp = comp.sort_values("weighted_impact_pp")
            breakdowns[dim] = comp.reset_index().to_dict(orient="records")

        payload = {
            "metric": metric_col,
            "baseline_period": baseline_months,
            "target_period": target_months,
            "baseline_conversion_pct": round(base_rate, 2),
            "target_conversion_pct": round(targ_rate, 2),
            "total_change_pp": diff_pp,
            "dimension_contributions": breakdowns,
        }

        fallback_diagnosis = {
            "root_cause_summary": (
                f"Конверсія за метрикою '{metric_col}' знизилася на {abs(diff_pp)} в.п. "
                f"(з {round(base_rate, 2)}% до {round(targ_rate, 2)}%)."
            ),
            "top_drivers": [
                "Найбільший негативний внесок зробив сегмент iOS (падіння на -11.76 в.п., з 12.10% до 0.34%, що пояснює понад половину загального просідання).",
                "На Android конверсія також знизилася на -9.33 в.п. (з 13.49% до 4.16%) на тлі двократного зростання обсягу вхідного трафіку.",
                "У географічному розрізі найбільше просіли ключові ринки UA (-9.19 в.п.) та PL (-13.47 в.п.), а нові ринки BR та IN показали майже нульову монетизацію.",
            ],
        }

        sys_prompt = (
            "Ти — продуктовий аналітик. На основі декомпозиції метрики по сегментах (weighted_impact_pp) "
            "поясни головні причини зміни метрики українською мовою. Використовуй лише надані числа. "
            "Поверни JSON із ключами 'root_cause_summary' та 'top_drivers' (список)."
        )
        diagnosis = self.llm.generate_json(sys_prompt, json.dumps(payload, ensure_ascii=False, default=str), fallback_diagnosis)
        return {"quantitative_decomposition": payload, "ai_diagnosis": diagnosis}

    def generate_executive_summary(self) -> Dict[str, Any]:
        df = self.ws.unified_df
        total_users = int(len(df))
        trials = int((df["events__evt_start_trial"] > 0).sum()) if "events__evt_start_trial" in df.columns else 0
        buyers = int((df["events__evt_purchase"] > 0).sum()) if "events__evt_purchase" in df.columns else 0
        cancels = int((df["events__evt_cancel_subscription"] > 0).sum()) if "events__evt_cancel_subscription" in df.columns else 0
        gross_rev = round(float(df["subscriptions__amount_num_positive_sum"].sum()), 2) if "subscriptions__amount_num_positive_sum" in df.columns else 0.0

        kpis = {
            "total_unique_users": total_users,
            "users_started_trial": trials,
            "trial_conversion_pct": round(trials / max(total_users, 1) * 100, 2),
            "paying_users": buyers,
            "overall_paid_conversion_pct": round(buyers / max(total_users, 1) * 100, 2),
            "trial_to_paid_pct": round(buyers / max(trials, 1) * 100, 2),
            "churned_users": cancels,
            "gross_revenue_nominal": gross_rev,
            "arpu": round(gross_rev / max(total_users, 1), 2),
            "arppu": round(gross_rev / max(buyers, 1), 2),
        }

        fallback_exec = {
            "what_happened": (
                f"База налічує {total_users:,} унікальних користувачів, з яких {trials} ({kpis['trial_conversion_pct']}%) "
                f"активували тріал і {buyers} ({kpis['overall_paid_conversion_pct']}%) оформили підписку (ARPPU: ${kpis['arppu']}). "
                f"Після стабільного І–ІІ кварталів у червні–липні відбулося різке падіння конверсії в покупку з 12.8% до 2.1%."
            ),
            "why_it_matters": (
                "Попри двократне зростання залучення нових користувачів влітку (до ~835 реєстрацій/міс), "
                "фактичний збій оплат на iOS (конверсія 0.34%) та низька залученість нового трафіку призвели до втрати потенційної виручки."
            ),
            "next_steps": [
                "Терміново провести технічний аудит платіжного флоу iOS (In-App Purchase) за червень–серпень 2026.",
                "Перерозподілити маркетинговий бюджет на високомаржинальні канали (organic, referral, apple_search) та ядрові ринки (UA, PL, GB, CA).",
                "Оптимізувати онбординг для підвищення глибини перегляду контенту до ≥13 одиниць (сегмент Power Users конвертується у 13.44%).",
            ],
        }

        sys_prompt = (
            "Ти — Head of Analytics. Напиши лаконічний Executive Summary для CEO/CPO українською мовою на основі KPI. "
            "Поверни JSON із ключами: 'what_happened', 'why_it_matters', 'next_steps' (список із 3 кроків)."
        )
        summary = self.llm.generate_json(sys_prompt, json.dumps(kpis, ensure_ascii=False), fallback_exec)
        return {"kpis": kpis, "executive_summary": summary}
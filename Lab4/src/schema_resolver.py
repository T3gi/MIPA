import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np


@dataclass
class TableRelationship:
    left_table: str
    right_table: str
    left_key: str
    right_key: str
    cardinality: str  # "1:1", "1:N", "N:1", "M:N"
    match_coverage_left: float
    match_coverage_right: float


@dataclass
class DataWorkspace:
    """Універсальний контейнер для довільної кількості таблиць (1 файл або багатотаблична реляційна схема)."""
    tables: Dict[str, pd.DataFrame]
    relationships: List[TableRelationship] = field(default_factory=list)
    primary_entity_table: Optional[str] = None
    primary_key: Optional[str] = None
    unified_df: Optional[pd.DataFrame] = None
    schema_summary: str = ""


class UniversalSchemaResolver:
    """
    Автоматично завантажує CSV/Excel/Parquet файли, очищає типові аномалії форматування,
    визначає зв'язки між таблицями (1:1, 1:N, N:1, M:N) за спільними ключами (*_id)
    або працює в режимі єдиної денормалізованої таблиці.
    """

    ID_PATTERN = re.compile(r"(^id$|_id$|^id_)", re.IGNORECASE)

    def __init__(self, auto_clean: bool = True):
        self.auto_clean = auto_clean

    def load_files(self, paths: List[str]) -> DataWorkspace:
        raw_tables: Dict[str, pd.DataFrame] = {}
        for path in paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Файл не знайдено: {path}")
            name = os.path.splitext(os.path.basename(path))[0]
            ext = os.path.splitext(path)[1].lower()
            if ext == ".csv":
                df = pd.read_csv(path)
            elif ext in (".xlsx", ".xls"):
                df = pd.read_excel(path)
            elif ext == ".parquet":
                df = pd.read_parquet(path)
            else:
                raise ValueError(f"Непідтримуваний формат файлу: {ext}")

            if df.empty:
                raise ValueError(f"Таблиця '{name}' порожня (0 рядків).")

            if self.auto_clean:
                df = self._normalize_dataframe(df, name)
            raw_tables[name] = df

        relationships = self._discover_relationships(raw_tables)
        primary_table, primary_key = self._identify_primary_entity(raw_tables, relationships)
        unified_df = self._build_unified_view(raw_tables, relationships, primary_table, primary_key)

        ws = DataWorkspace(
            tables=raw_tables,
            relationships=relationships,
            primary_entity_table=primary_table,
            primary_key=primary_key,
            unified_df=unified_df,
        )
        ws.schema_summary = self._render_schema_markdown(ws)
        return ws

    def _normalize_dataframe(self, df: pd.DataFrame, table_name: str) -> pd.DataFrame:
        """Базова нормалізація: пробіли, регістр категорій, дати, числові суми з комами."""
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]

        for col in df.columns:
            if self.ID_PATTERN.search(col):
                non_null = df[col].dropna()
                if len(non_null) > 0 and pd.api.types.is_numeric_dtype(non_null):
                    if np.all(np.isclose(non_null % 1, 0)):
                        df[col] = df[col].astype("Int64")

        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

            if any(tok in col.lower() for tok in ("date", "timestamp", "time", "created", "updated")):
                parsed = pd.to_datetime(df[col], format="mixed", dayfirst=True, errors="coerce")
                if parsed.notna().mean() > 0.7:
                    df[f"{col}_dt"] = parsed

            if any(tok in col.lower() for tok in ("amount", "price", "revenue", "cost", "sum", "total")):
                numeric_try = pd.to_numeric(
                    df[col].astype(str).str.replace(",", ".", regex=False), errors="coerce"
                )
                if numeric_try.notna().mean() > 0.7:
                    df[f"{col}_num"] = numeric_try

        if "country" in df.columns:
            country_map = {
                "ua": "UA", "Україна": "UA", "Ukraine": "UA",
                "Poland": "PL", "Germany": "DE",
                "United States": "US", "USA": "US",
                "United Kingdom": "GB", "UK": "GB",
            }
            df["country"] = df["country"].replace(country_map)

        if "platform" in df.columns:
            df["platform"] = df["platform"].replace(
                {"ios": "iOS", "IOS": "iOS", "android": "Android", "ANDROID": "Android"}
            )

        if "currency" in df.columns:
            df["currency"] = df["currency"].str.upper().replace({"$": "USD"})

        if "marketing_channel" in df.columns:
            df["marketing_channel"] = df["marketing_channel"].str.lower()

        if "event_name" in df.columns:
            df["event_name"] = df["event_name"].str.lower().str.replace(" ", "_", regex=False)

        return df

    def _get_candidate_keys(self, df: pd.DataFrame) -> List[str]:
        return [c for c in df.columns if self.ID_PATTERN.search(c)]

    def _discover_relationships(self, tables: Dict[str, pd.DataFrame]) -> List[TableRelationship]:
        if len(tables) < 2:
            return []

        rels: List[TableRelationship] = []
        names = list(tables.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                t1, t2 = names[i], names[j]
                df1, df2 = tables[t1], tables[t2]
                keys1 = set(self._get_candidate_keys(df1))
                keys2 = set(self._get_candidate_keys(df2))
                shared_keys = sorted(keys1.intersection(keys2))

                for key in shared_keys:
                    s1 = df1[key].dropna()
                    s2 = df2[key].dropna()
                    if len(s1) == 0 or len(s2) == 0:
                        continue
                    set1, set2 = set(s1.unique()), set(s2.unique())
                    inter = set1.intersection(set2)
                    if not inter:
                        continue

                    uniq1 = s1.nunique() == len(s1)
                    uniq2 = s2.nunique() == len(s2)
                    if uniq1 and uniq2:
                        card = "1:1"
                    elif uniq1 and not uniq2:
                        card = "1:N"
                    elif not uniq1 and uniq2:
                        card = "N:1"
                    else:
                        card = "M:N"

                    rels.append(
                        TableRelationship(
                            left_table=t1,
                            right_table=t2,
                            left_key=key,
                            right_key=key,
                            cardinality=card,
                            match_coverage_left=round(len(inter) / max(len(set1), 1), 4),
                            match_coverage_right=round(len(inter) / max(len(set2), 1), 4),
                        )
                    )
        return rels

    def _identify_primary_entity(
        self, tables: Dict[str, pd.DataFrame], rels: List[TableRelationship]
    ) -> Tuple[Optional[str], Optional[str]]:
        if len(tables) == 1:
            t_name = next(iter(tables.keys()))
            keys = self._get_candidate_keys(tables[t_name])
            return t_name, (keys[0] if keys else None)

        score: Dict[Tuple[str, str], int] = {}
        for r in rels:
            if r.cardinality in ("1:N", "1:1"):
                score[(r.left_table, r.left_key)] = score.get((r.left_table, r.left_key), 0) + 2
            if r.cardinality in ("N:1", "1:1"):
                score[(r.right_table, r.right_key)] = score.get((r.right_table, r.right_key), 0) + 2
            if "user" in r.left_table.lower():
                score[(r.left_table, r.left_key)] = score.get((r.left_table, r.left_key), 0) + 1
            if "user" in r.right_table.lower():
                score[(r.right_table, r.right_key)] = score.get((r.right_table, r.right_key), 0) + 1

        if score:
            best_pair = max(score.items(), key=lambda kv: kv[1])[0]
            return best_pair[0], best_pair[1]

        first_t = next(iter(tables.keys()))
        return first_t, None

    def _build_unified_view(
        self,
        tables: Dict[str, pd.DataFrame],
        rels: List[TableRelationship],
        primary_table: Optional[str],
        primary_key: Optional[str],
    ) -> pd.DataFrame:
        if len(tables) == 1 or not primary_table or not primary_key:
            return tables[primary_table].copy()

        base = tables[primary_table].drop_duplicates(subset=[primary_key]).copy()

        for t_name, df in tables.items():
            if t_name == primary_table or primary_key not in df.columns:
                continue

            sub = df.drop_duplicates().dropna(subset=[primary_key]).copy()
            if sub[primary_key].nunique() == len(sub):
                cols_to_add = [c for c in sub.columns if c != primary_key]
                renamed = {c: f"{t_name}__{c}" for c in cols_to_add}
                base = base.merge(sub[[primary_key] + cols_to_add].rename(columns=renamed), on=primary_key, how="left")
            else:
                agg_df = sub.groupby(primary_key).size().rename(f"{t_name}__row_count").to_frame()

                if "event_name" in sub.columns:
                    piv = pd.crosstab(sub[primary_key], sub["event_name"])
                    piv.columns = [f"{t_name}__evt_{c}" for c in piv.columns]
                    agg_df = agg_df.join(piv, how="left")

                num_cols = [c for c in sub.select_dtypes(include=[np.number]).columns if not self.ID_PATTERN.search(c)]
                for nc in num_cols:
                    if "amount" in nc:
                        pos = sub[sub[nc] > 0]
                        agg_df[f"{t_name}__{nc}_positive_sum"] = pos.groupby(primary_key)[nc].sum()
                    agg_df[f"{t_name}__{nc}_sum"] = sub.groupby(primary_key)[nc].sum()

                base = base.merge(agg_df, on=primary_key, how="left")

        for c in base.columns:
            if "__row_count" in c or "__evt_" in c or c.endswith("_sum"):
                base[c] = base[c].fillna(0)

        return base

    def _render_schema_markdown(self, ws: DataWorkspace) -> str:
        lines = ["### Автоматично виявлена схема даних\n"]
        mode = "Єдина таблиця (Single-Table)" if len(ws.tables) == 1 else f"Мультитаблична схема ({len(ws.tables)} таблиць)"
        lines.append(f"- **Режим роботи:** {mode}")
        if ws.primary_entity_table:
            lines.append(f"- **Головна сутність:** `{ws.primary_entity_table}` (ключ: `{ws.primary_key}`)")
        lines.append("\n**Таблиці:**")
        for name, df in ws.tables.items():
            lines.append(f"- `{name}`: {df.shape[0]:,} рядків × {df.shape[1]} колонок")

        if ws.relationships:
            lines.append("\n**Виявлені зв'язки (Join Graph):**")
            for r in ws.relationships:
                lines.append(
                    f"- `{r.left_table}.{r.left_key}` ↔ `{r.right_table}.{r.right_key}` "
                    f"[{r.cardinality}] (покриття: {r.match_coverage_left*100:.1f}% / {r.match_coverage_right*100:.1f}%)"
                )
        return "\n".join(lines)
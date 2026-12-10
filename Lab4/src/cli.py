import argparse
import json
from analyst_engine import AIAnalystAssistant


def main():
    parser = argparse.ArgumentParser(description="AI-підкріплений продуктовий асистент-аналітик")
    parser.add_argument("--files", nargs="+", required=True, help="Шлях до 1 або кількох CSV/Excel/Parquet файлів")
    parser.add_argument(
        "--task",
        choices=["all", "eda", "hypotheses", "nlq", "drop", "summary"],
        default="all",
        help="Режим аналізу",
    )
    parser.add_argument("--query", type=str, default="Покажи топ-10 країн за виручкою", help="Запит природною мовою для --task nlq")
    parser.add_argument("--provider", choices=["auto", "openai", "gemini", "offline_fallback"], default="auto")
    args = parser.parse_args()

    assistant = AIAnalystAssistant(file_paths=args.files, provider=args.provider)
    print(assistant.ws.schema_summary)
    print("=" * 80)

    if args.task in ("all", "eda"):
        print("\n[1] АВТОМАТИЧНИЙ EDA:")
        print(json.dumps(assistant.auto_eda(), ensure_ascii=False, indent=2, default=str))

    if args.task in ("all", "hypotheses"):
        print("\n[2] ГЕНЕРАЦІЯ ГІПОТЕЗ:")
        print(json.dumps(assistant.suggest_hypotheses(), ensure_ascii=False, indent=2, default=str))

    if args.task in ("all", "nlq"):
        print(f"\n[3] NATURAL LANGUAGE TO PANDAS ('{args.query}'):")
        print(json.dumps(assistant.nl_to_pandas(args.query), ensure_ascii=False, indent=2, default=str))

    if args.task in ("all", "drop"):
        print("\n[4] ПОЯСНЕННЯ АНОМАЛІЙ (січень–травень vs червень–липень 2026):")
        res = assistant.explain_metric_drop(
            metric_col="events__evt_purchase",
            date_col="registration_date_dt",
            baseline_months=["2026-01", "2026-02", "2026-03", "2026-04", "2026-05"],
            target_months=["2026-06", "2026-07"],
        )
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))

    if args.task in ("all", "summary"):
        print("\n[5] EXECUTIVE SUMMARY:")
        print(json.dumps(assistant.generate_executive_summary(), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
"""Command line entry point: ``python -m seqwater_forecast``."""

import argparse
import json

from . import pipeline, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SEQ water storage forecast end to end.")
    parser.add_argument("--raw-dir", default="data/raw", help="folder with the raw Seqwater and BoM files")
    parser.add_argument("--out-dir", default="docs", help="where results.json and index.html are written")
    parser.add_argument("--repo-url", default="https://github.com/", help="link shown on the dashboard")
    args = parser.parse_args()

    results = pipeline.run(args.raw_dir, f"{args.out_dir}/results.json")
    page = report.render(f"{args.out_dir}/results.json", f"{args.out_dir}/index.html", args.repo_url)
    print(json.dumps({"metrics": results["metrics"], "forecast": results["forecast"]}, indent=2))
    print(f"Dashboard written to {page}")


if __name__ == "__main__":
    main()

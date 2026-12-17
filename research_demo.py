from tools.research import search_research


def main() -> int:
    result = search_research("Generative AI education benefits risks")
    print("Research Results:")
    print("Total results:", result["total_results"])
    print("Source:", result["source"])

    for item in result["results"]:
        print(f"\nType: {item['type']}")
        print("Finding:", item["content"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

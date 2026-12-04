from src import CLI
import fire


def main() -> None:
    """Launch the RAG command-line interface with Fire."""
    try:
        fire.Fire(CLI)
    except Exception as e:
        print(e)


if __name__ == "__main__":
    main()

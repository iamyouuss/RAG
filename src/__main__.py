from src import CLI
import sys
import fire


def main() -> None:
    """Launch the RAG command-line interface with Fire."""
    try:
        fire.Fire(CLI)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(130)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

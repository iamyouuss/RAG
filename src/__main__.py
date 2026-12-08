from src import CLI
import fire


def main() -> None:
    """Launch the RAG command-line interface with Fire."""
    try:
        fire.Fire(CLI)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()

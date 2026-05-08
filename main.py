import sys
import subprocess


def main():
    args = sys.argv[1:]

    if "--ingest" in args:
        from app.vectorstore.ingest import ingest_pipeline
        force = "--force" in args
        result = ingest_pipeline(force=force)
        print(result)
    else:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", "frontend/streamlit_app.py"],
            check=True,
        )


if __name__ == "__main__":
    main()

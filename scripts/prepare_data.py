"""問題を一度だけ読み込んで、本番ではインターネットにつながずに使えるようにしておく（download.sh が呼ぶ）。
版（コミット）は、測定に使ったもの。ツール操作（BFCL）の問題は、評価ツールに入っている。"""
import datasets

DATA = [
    ("sbintuitions/JamC-QA", None, "ec2f8a34b1cfb9dcd8c50583eb688ef2ee3fb671"),
    ("MathArena/aime_2026", "default", "d61f486805306e6e6b5913504c07763a99e1b112"),
    ("tokyotech-llm/M-IFEval-Ja", None, "f42d9f0c9bd3e1be76b47c84143cd94d98eada8b"),
    ("livecodebench/code_generation_lite", "v6", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"),
]
if __name__ == "__main__":
    for repo, name, rev in DATA:
        # LiveCodeBench は、配布元の読み込み用スクリプトを動かす必要がある
        kw = {"trust_remote_code": True} if repo.startswith("livecodebench/") else {}
        d = datasets.load_dataset(repo, name, revision=rev, **kw)
        print(repo, {k: len(v) for k, v in d.items()}, flush=True)
    import lighteval.tasks.swallow  # noqa: F401  評価ツールが、読み込まれたときに取りに行くファイルも、ここで済ませておく

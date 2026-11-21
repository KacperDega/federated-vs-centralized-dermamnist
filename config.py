import tomllib


def load_config(path: str = "pyproject.toml") -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)["tool"]["flwr"]["app"]["config"]
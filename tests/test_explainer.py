"""comprehensive_explain.html shows a copy of the code. These tests fail when the copy is out of date."""

import ast
import html
import re

import config

PAGE = (config.HERE / "comprehensive_explain.html").read_text(encoding="utf-8")


def code_blocks():
    """Every piece of code on the page, as (file, code), without the colours and explanations."""
    blocks = []
    for file, block in re.findall(r'<figure class="code"><figcaption>(.*?), lines? .*?<code>(.*?)</code></pre>', PAGE, re.S):
        block = re.sub(r'<span class="nt".*?</span>', "", block, flags=re.S)      # an explanation between the lines
        lines = [re.sub(r"<.*?>", "", line.partition(">")[2]) for line in block.split('<span class="l"')[1:]]
        blocks.append((file, "\n".join(html.unescape(line).rstrip() for line in lines)))
    return blocks


def test_the_code_on_the_page_matches_the_project():
    blocks = code_blocks()
    assert len(blocks) > 100   # if this fails, the page's HTML changed and code_blocks() must change too
    for file, code in blocks:
        source = (config.HERE / file).read_text(encoding="utf-8")
        assert f"\n{code}\n" in f"\n{source}\n", f"comprehensive_explain.html shows old code from {file}:\n\n{code}"


def test_every_function_is_on_the_page():
    missing = []
    for path in [*config.HERE.glob("*.py"), *(config.HERE / "evals").glob("*.py")]:
        file = path.relative_to(config.HERE).as_posix()
        for item in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if f'id="f-{re.sub("[/.]", "-", file)}--{item.name}"' not in PAGE:
                    missing.append(f"{file}: {item.name}")
    assert not missing, f"not explained in comprehensive_explain.html: {missing}"

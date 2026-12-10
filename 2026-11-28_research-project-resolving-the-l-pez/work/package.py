from pathlib import Path
import hashlib
import re
import shutil
import zipfile

project = Path(__file__).resolve().parent.parent
research = project / "research"
output = project / "outputs"
manifest = research / "certificates" / "SHA256SUMS.txt"
required = {"README.md", "RESEARCH_LOG.md", "LITERATURE_REVIEW.md", "CONJECTURE.md",
            "PROOF_MAIN.md", "PROOF_INDEPENDENT.md", "GENERALIZATION.md", "COUNTEREXAMPLES.md",
            "COMPUTATION.md", "REVIEW_REPORT.md", "paper/main.tex", "paper/main.pdf",
            "paper/references.bib", "scripts/verify.py", "scripts/exact_certificate.py",
            "certificates/results.json"}
required.update(f"agents/agent_{key}.md" for key in "ABCDEFG")
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

files = sorted(p for p in research.rglob("*") if p.is_file() and p != manifest)
relative_names = {p.relative_to(research).as_posix() for p in files}
assert required <= relative_names, required - relative_names
assert digest(research/"certificates/results.json") == "def517212246297f39af4fdcb507d203095e13ccfc01f1baef2d09b1ad9d8b8d"
review = (research/"REVIEW_REPORT.md").read_text(encoding="utf-8")
for source in list((research/"paper").glob("*.tex"))+[research/"paper/references.bib"]:
    assert digest(source) in review, source.name
manifest.write_bytes("".join(f"{digest(f)}  {f.relative_to(research).as_posix()}\n" for f in files).encode("utf-8"))
for markdown in research.rglob("*.md"):
    for target in re.findall(r"\]\(([^)\s]+)\)", markdown.read_text(encoding="utf-8")):
        if target.startswith(("http:", "https:", "#")): continue
        if not (markdown.parent / target.split("#")[0]).exists():
            raise ValueError((markdown, target))
shutil.copytree(research, output/"research", dirs_exist_ok=True)
files.append(manifest)
archive = output/"Uniform_Circle_Research.zip"
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=8) as z:
    for f in sorted(files):
        z.write(f, f.relative_to(project).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist()) == len(files)
    for f in files:
        assert hashlib.sha256(z.read(f.relative_to(project).as_posix())).hexdigest() == digest(f)
        assert digest(output/f.relative_to(project)) == digest(f)
print("Package verified:",len(files),"files,",archive.stat().st_size,"bytes; SHA256",digest(archive))


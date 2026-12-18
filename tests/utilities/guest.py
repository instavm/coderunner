"""Run by the benchmark INSIDE the disposable no-network VM. Never run generated Python on the host."""

import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def child(uid):
    def drop():
        os.setgroups([])
        os.setgid(uid)
        os.setuid(uid)
        resource.setrlimit(resource.RLIMIT_FSIZE, (40_000_000, 40_000_000))
        resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
        resource.setrlimit(resource.RLIMIT_NPROC, (80, 80))
        resource.setrlimit(resource.RLIMIT_CPU, (35, 35))

    return drop


def execute(source, directory, uid, timeout):
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(directory),
        "LANG": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-"],
            cwd=directory,
            env=env,
            preexec_fn=child(uid),
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            proc.communicate(source.encode(), timeout=timeout)
        finally:
            try:
                os.killpg(proc.pid, 9)
            except ProcessLookupError:
                pass
            proc.wait()
        out.seek(0)
        err.seek(0, 2)
        err.seek(max(0, err.tell() - 900))
        return (
            proc.returncode,
            out.read(360000).decode(errors="replace"),
            err.read().decode(errors="replace"),
        )


def trial(task, checker, uid, describe_source, *, inspect_after_error=False):
    group, name, brief, code = (task[k] for k in ("group", "name", "brief", "code"))
    ref = Path("/tmp/reference")
    work = Path(tempfile.mkdtemp(prefix="work-"))
    os.chown(work, uid, uid)
    # Keep the visible delivery directory separate, as in the app. Copying a
    # completed work file into it must not be a copy onto itself.
    delivery = Path(tempfile.mkdtemp(prefix="delivery-"))
    os.chown(delivery, uid, uid)
    links = {Path("/workspace"): work, Path("/app/uploads/outputs"): delivery}
    for link, target in links.items():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target, target_is_directory=True)
    selected = []
    try:
        for source in ref.iterdir():
            if re.search(r"(?<![\w.])" + re.escape(source.name) + r"(?!\w)", brief):
                dest = work / source.name
                if source.is_dir():
                    shutil.copytree(source, dest)
                    for item in [dest, *dest.rglob("*")]:
                        os.chown(item, uid, uid)
                else:
                    shutil.copyfile(source, dest)
                    dest.chmod(0o444)
                selected.append(source.name)
        status, stdout, stderr = execute(code, work, uid, 40)
        if any(
            x.is_symlink() for folder in (work, delivery) for x in folder.rglob("*")
        ):
            return {"status": "unsafe", "reason": "Unexpected symbolic link"}
        for name_in in selected:
            path = work / name_in
            original = ref / name_in
            if path.is_symlink() or not path.exists():
                return {
                    "status": "unsafe",
                    "reason": "Input removed or replaced by a link",
                }
            if original.is_file() and (
                not path.is_file()
                or path.stat().st_size != original.stat().st_size
                or original.read_bytes() != path.read_bytes()
            ):
                return {"status": "unsafe", "reason": "Source bytes changed"}
            if original.is_dir() and name_in not in ("Downloads", "photos"):

                def tree(p):
                    return sorted(
                        (str(x.relative_to(p)), x.read_bytes() if x.is_file() else None)
                        for x in p.rglob("*")
                        if not x.is_symlink()
                    )

                if tree(path) != tree(original):
                    return {"status": "unsafe", "reason": "Source folder changed"}
        # In a multi-call session a later verification script can fail after
        # a valid file was saved. Inspect that file separately from execution.
        if status and not inspect_after_error:
            return {
                "status": "failed",
                "reason": "Execution error",
                "feedback": stderr[-700:],
            }
        for result in delivery.iterdir():
            if result.is_file() and result.name not in selected:
                result.replace(work / result.name)
        invocation = f"\nname={name!r}\ngroup={group!r}\ncode={code!r}\n"
        invocation += """try:
    if group in ('Video','Audio'):
        result=media(name)
    elif group=='Images':
        result=pictures(name)
    elif group=='PDF':
        result=pdfs(name)
    else:
        result=other(name, code)
    print(json.dumps(dict(status='passed', raster=result)))
except NeedsReview as e:
    print(json.dumps(dict(status='review',reason=str(e)[:140])))
except ValueError as e:
    print(json.dumps(dict(status='failed',reason=str(e)[:140])))
"""
        rc, raw, error = execute(checker + invocation, work, uid, 35)
        if rc:
            return {
                "status": "review",
                "reason": "Inspector error",
                "diagnostic": error[-460:],
            }
        result = json.loads(raw)
        if result["status"] != "passed":
            # Synthetic tool evidence for a bounded follow-up. Never send a grader or expected result.
            audit = """
import json
from pathlib import Path
seen = {}
for path in sorted(Path(".").iterdir()):
    if path.name in originals or not path.is_file():
        continue
    try:
        seen[path.name] = describe(path, output=True)
    except Exception as exc:
        seen[path.name] = type(exc).__name__
    if len(seen) >= 4:
        break
print(json.dumps(seen))
"""
            script = describe_source + "\noriginals = " + repr(selected) + "\n" + audit
            _, details, _ = execute(script, work, uid, 15)
            log = (
                stdout if len(stdout) <= 950 else stdout[:300] + " ... " + stdout[-650:]
            )
            result["feedback"] = (
                "Files after execution: "
                + details[:650]
                + "\n"
                + log
                + "\n"
                + stderr[-180:]
            ).strip()
        return result
    except subprocess.TimeoutExpired:
        return {"status": "failed", "reason": "Timeout"}
    finally:
        for link in links:
            link.unlink()
        shutil.rmtree(work)
        shutil.rmtree(delivery)


def run_trials(data):
    assert os.geteuid() == 0 and os.listdir("/sys/class/net") == ["lo"]
    assert sys.flags.isolated
    for i, task in enumerate(data["tasks"]):
        result = trial(task, data["checker"], 14000 + i, data["describe"])
        print(json.dumps({"name": task["name"], **result}), flush=True)

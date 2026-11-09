# Rosales hosted validation · 9 November 2026

The private GitHub source repository is initialized. All four jobs passed in [workflow run 42718274831](https://github.com/alejandrorosales07/rosales/actions/runs/42718274831), checking commit `cb3764a6c5208fa72415dc9b33939ca3d4ce9f22`.

| Job | Result |
|---|---|
| Ubuntu portable checks | 30 passed; no skips, failures or errors |
| Windows portable checks | 30 passed; no skips, failures or errors |
| Installed Linux backend | 592 passed, 3 optional native FEM cases skipped; no failures or errors |
| Native Linux Slicer 5.12.4 | All six synthetic integration jobs passed with one consistent desktop payload |

The installed backend verified 102 source/package resources and confirmed all loaded application modules came from the installed wheel. The optional FEM skips require separately verified CGAL/GetDP tools. Slicer checks cover synthetic review, lifecycle, display preview, usability, research tools and the separate GRACE schema. They do not execute fresh neural inference or establish anatomical accuracy, native Windows interaction or interactive OpenGL rendering.

The first hosted run exposed two environment issues: Git's Windows checkout converted the bundled extensionless license to CRLF, and the clean Linux runner lacked Slicer's XCB runtime libraries. The integrity check correctly rejected the changed license bytes. The follow-up commit fixes checkout rules and CI prerequisites, leaving application source and numerical defaults unchanged. The production integrity checks remain enabled. `records/repository_setup_20261109/hosted_ci_attempt1.json` retains that first result and a real Git checkout reproduction; `hosted_ci_success.json` records the successful run and verified artifact hashes.

The approved upload contained 369 files, all verified byte-for-byte against its archive before the initial commit. `UPLOAD_MANIFEST.json` is a historical receipt for that approved import, not a manifest of subsequent commits. A following documentation-only commit records the results above; the checked application, tests, build scripts and workflow are unchanged by that receipt commit.

Publication remains unapproved. Remaining acceptance evidence and third-party model/integration terms are listed in `PUBLICATION.md` and `RELEASE_READINESS.json`. The repository and existing website remain private, public software downloads remain disabled, and no author or researcher was contacted.

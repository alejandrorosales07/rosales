# Windows acceptance test · 0.25.1 candidate

Use this procedure after extracting Rosales_Desktop_0251.zip. It covers the full workflow without changing model settings. Keep earlier results and original scans.

1. Close all older Slicer windows. Launch the new folder's **Rosales_Desktop/Launch_Rosales.cmd**. Confirm the window title includes **Rosales 0.25.1**. Remove older module paths if the app reports a duplicate installation.
2. Open Setup and choose **Open saved results**. Use the main preparation action until viewing tools are ready. After any Ubuntu/Python installer or restart, finish Ubuntu's account prompts and use **Check computer again**. The advanced paths should normally stay untouched.
3. From Start, open a known participant ZIP. Confirm it verifies and opens automatically with named tissues, correct MRI orientation, 14 standard tissue rows (or 11 for a GRACE result), and the expected T1/T2/FLAIR choices. Record any unexpected status or missing modality.
4. Isolate several tissues, scroll through all three slice views and switch original/revised labels. Check contours against MRI. Try 3D on one tissue; change opacity, enable/disable **Smooth 3D preview only**, then return to 2D. Saved measurements should stay unchanged. Interactive rendering is specifically part of this test.
5. Open a second result, then reopen the first from Recent. Open an extracted folder and a manifest file too. Confirm no stale tissue overlay remains from the previous participant. For a completed project, save a short note, close Slicer, relaunch and reopen its AutoUniform.project.json. The saved result/note should return without inference.
6. For a fresh standard run, choose Setup → **Analyze T1 + T2 scans** → **Prepare and check analysis tools**. Wait for **Setup verified**. Choose one good participant's original T1/T2 scans, optionally its matching FLAIR, a new project folder and default processing options. Run Analyze participant. Keep the laptop powered and follow its actual stage log; first-time downloads are separate from inference.
7. Confirm final verification opens the new result automatically, with no fallback to an earlier mask. If FLAIR was included, confirm native-FLAIR burden and LST candidate overlays are available; without FLAIR, WMH must be shown unavailable, not zero. Review tissue/WMH outputs anatomically; a successful process is not proof that every label is correct.
8. On a disposable new test run, try Stop and wait for cancellation. Reopen the project and resume the saved run. If the app or computer interrupts a task, use Saved runs and recovery; completed results must still reopen. Do not intentionally crash a run containing your only copy of notes/results.
9. If used, try optional GRACE separately and open its saved prediction.json. Its 11-tissue identities must stay separate from the standard 14 confirmed identities. Optional QC/comparison tools should save separate reports and leave the original MRI/masks unchanged.
10. If anything fails, capture the visible error, current stage and elapsed time. Use **Copy diagnostics**, review its redaction, and retain the local log/project. Tell us whether it happened during download, inference, verification, display, switching participants or shutdown.

Expected pass: no application closure, correct participant/results reopened, exact saved data retained, successful fresh processing/verification/display and usable slice/3D interaction. Report computer/Windows/WSL/Slicer versions and which steps were exercised. CI definitions and Linux checks do not replace this test.

PUBLICATION.md lists the upstream model-rights item separately. No automatic public upload or author contact occurs during these tests.


Record actual observations in `release_kit/ACCEPTANCE_RECORD_TEMPLATE.json`. For an upgrade check, configure an older processing package: the new app should stop before its CLI runs, display “Processing tools do not match this app” and open Setup. Prepare the selected task and retry. Old data are retained.

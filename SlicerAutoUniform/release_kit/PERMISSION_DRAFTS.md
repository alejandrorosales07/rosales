# Unsent permission and clarification drafts

Prepared for Alejandro Rosales. **Nothing has been sent. Do not send without a later explicit instruction.** These drafts describe the proposed free research distribution and imply no endorsement or approval.

## ForkNet+ — free research integration

Potential contact verified in the SHARM paper and current author laboratory page: Prof. Essam A. Rashed, rashed@gsis.u-hyogo.ac.jp. Sources: https://rashedlab.github.io/ and https://rashedlab.github.io/assets/publications/pdf/Rashed2025BSPC.pdf . A corresponding author is not necessarily the only rights holder.

Subject: ForkNet+ permission for a free MRI research desktop workflow

Dear Professor Rashed,

I am developing Rosales, a free MRI research desktop workflow that connects local processing, measurements and visual review in 3D Slicer. I would like to make it available to researchers for noncommercial evaluation and research.

Our implementation can download the ForkNet+ files at commit `8655f76ed15999b26a5eb8975187417ed9091d7b`, convert their format and run inference locally. We do not include your original weights, notebooks or demonstration MRI in our software download. We would retain required attribution and the SHARM citation.

Could you confirm the license or written terms covering research inference, weight-format conversion, our independently written adapter and a public downloader fetching from your official source? Please also clarify terms for a small derived, unlabelled intensity-landmark profile, or whether it should be omitted. We are not requesting clinical or commercial use. Please identify any additional rights holders, restrictions or preferred distribution procedure.

Thank you,
Alejandro Rosales

## GRACE — optional local desktop use

Potential project contacts from https://github.com/lab-smile/GRACE : Skylar Stolte (skylastolte4444@phhp.ufl.edu) and Dr. Ruogu Fang (ruogu.fang@bme.ufl.edu). Neither has been contacted by this work.

Subject: Clarifying GRACE weight terms for an optional research desktop workflow

Dear GRACE team,

I am preparing Rosales, a free MRI research desktop workflow in 3D Slicer. I would like to offer GRACE as an optional, separately prepared T1-only method, retaining its distinct 11-tissue schema, provenance and attribution.

I understand that the code is MIT while the weights have separate noncommercial research terms, including no redistribution and no production deployment. Each researcher would obtain weights directly from your official source for local use. We would not host, mirror, bundle or sublicense them, or operate a remote inference service.

Could you clarify whether that optional integration in a publicly downloadable desktop app is permitted under MODEL_LICENSE, particularly the production-deployment restriction? Please specify any required acknowledgment, notice or access procedure. We are not requesting clinical or commercial deployment.

Thank you,
Alejandro Rosales

## brainles-hd-bet — inconsistent license information

Potential maintainer contact from the official 0.0.11 PyPI record: Florian Kofler (florian.kofler@tum.de), https://pypi.org/project/brainles-hd-bet/0.0.11/ . Confirm the current preferred contact before any future send.

Subject: License clarification for brainles-hd-bet 0.0.11

Dear maintainer,

I am preparing Rosales, a free MRI research workflow that separately installs brainles-hd-bet 0.0.11 for LST preprocessing. Its PyPI metadata says AGPL-3.0, while the official wheel's embedded LICENSE contains Apache-2.0. The wheel SHA-256 is `c5118bfadfaedb98b25319b20a5909eb8a6227bc6516f882a787023fd14231b1`.

Could you clarify the applicable terms for that release and its modifications, including any additional notices or corresponding-source steps for our integration? We have not changed or redistributed your wheel and want to describe it accurately.

Thank you,
Alejandro Rosales

## LST-AI — exact weights and atlas

Potential recipient: the official maintainers' preferred contact at https://github.com/CompImg/LST-AI . No email is guessed here.

Subject: Terms and attribution for LST-AI v2.0.0-data

Dear LST-AI team,

I am preparing Rosales, a free research desktop workflow whose optional T1 + FLAIR path invokes LST-AI source commit `69e1ad0c57fd2b16e04cabae038a16749965e069` and downloads the official v2.0.0-data/lst_data.zip bundle, SHA-256 `9ded65c3d09725772321f14a2913616b263061001a37cfe45ba975e770b81dd1`. We do not host or bundle those assets.

Could you confirm whether the source MIT license covers all three PyTorch weights and the three MNI atlas files, or identify their separate terms and attribution? We retain the LST-AI citation and describe its results as lesion candidates from an MS-trained method, without established vascular-WMH accuracy or clinical suitability.

Thank you,
Alejandro Rosales

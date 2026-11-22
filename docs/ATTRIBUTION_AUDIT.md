# Citation and attribution audit

Status of this file: a working checklist for the author, not a finished bibliography. Every statement below comes from a
file in this repository, from the metadata or source code of the installed packages, or from search-result listings
(titles, snippets and abstracts) that were read. No paper was opened and read in full. A reference counts as
**SUPPORTED** here only when its bibliographic record was seen AND the specific content it is cited for appeared in a
source that was read (an abstract, the package metadata or the library's own docstring). Otherwise it is **UNVERIFIED**.
Nothing in this audit is a claim that code or text is original: where a keyword search found nothing, the audit says "not
found in a keyword search". Please check every entry yourself against Google Scholar.

## 1. References in README.md and docs/

Details were reduced to the fields marked verified (see the comment above the README reference list).

| # | Reference as listed in README.md | Claim it is cited for | Cited where | Status | Notes |
|---|---|---|---|---|---|
| 1 | Lawhern, Solon, Waytowich, Gordon, Hung, Lance (2018). EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces. J. Neural Eng. 15(5), 056013. | EEGNet is the network architecture used. | README (braindecode bullet, references), `viva_notes.md` Q4 | SUPPORTED | The IOP listing gives the title, authors, J. Neural Eng. volume 15, number 5, 056013. The abstract snippet read ("compact convolutional neural network", "limited data") and braindecode's EEGNet docstring ("EEGNet model from Lawhern et al (2018)") support the claim. |
| 2 | Schirrmeister et al. (2017). Deep learning with convolutional neural networks for EEG decoding and visualization. Human Brain Mapping. | braindecode, the library that provides `EEGNet` here, was introduced by this article. | README (braindecode bullet, references) | SUPPORTED for the claim; volume, issue and pages UNVERIFIED (removed) | The installed braindecode METADATA (lines 223-242) asks users to cite this article as the one that introduced braindecode and gives title, the author list as in the README, journal Human Brain Mapping, year 2017 and DOI 10.1002/hbm.23730. Volume, issue and pages are not in that record and were removed from the README. |
| 3 | Tangermann, Müller, Aertsen, Birbaumer, Braun, Brunner, et al. (2012). Review of the BCI Competition IV. Front. Neurosci. 6, 55. | The dataset (BCI Competition IV dataset 2a). | README (Dataset line, references), `viva_notes.md` Q2 | SUPPORTED | The Frontiers listing gives "Front. Neurosci. 6:55", DOI 10.3389/fnins.2012.00055 and an author list beginning with these six names. The installed MOABB source cites the same article as reference [1] of `BNCI2014_001`. |
| 4 | Ramoser, Müller-Gerking, Pfurtscheller (2000). Optimal spatial filtering of single trial EEG during imagined hand movement. IEEE Trans. Rehabil. Eng. 8, 441-446. | The CSP method used by the baseline; also cited for "imagined hand movement changes EEG over central areas". | README (CSP line, references), `viva_notes.md` Q1, Q16 | UNVERIFIED for "this paper is the source of CSP as implemented in MNE"; SUPPORTED for spatial filters on single-trial EEG during imagined hand movement | The abstract snippet read says spatial filters for multichannel EEG extract discriminatory information during left- and right-hand movement imagery. The abstract does not use the name "CSP", and the installed MNE `CSP` docstring cites Koles et al. (1990) and others, not this paper. The issue number was removed. |
| 5 | Jayaram, Barachant (2018). MOABB: trustworthy algorithm benchmarking for BCIs. J. Neural Eng. 15, 066011. | MOABB, the library that downloads and epochs the data. | README (MOABB bullet, references) | SUPPORTED for "MOABB exists and is described here"; the specific functions used come from the installed source | The IOP listing gives "2018 J. Neural Eng. 15 066011". The installed MOABB METADATA asks users to cite "MOABB and the related publications" and gives a software citation (Zenodo, DOI 10.5281/zenodo.10034223, Aristimunha et al.), which the README does not list. The issue number was removed. |
| 6 | Gramfort, Luessi, Larson, Engemann, Strohmeier, Brodbeck, et al. (2013). MEG and EEG data analysis with MNE-Python. Front. Neurosci. 7, 267. | MNE-Python, used for CSP, the standard montage and scalp maps. | README (MNE-Python bullet, references) | SUPPORTED for "MNE-Python is described here" | The Frontiers listing gives "Front. Neurosci. 7:267", DOI 10.3389/fnins.2013.00267 and the same first authors. That CSP, montage and topomap functions exist in MNE comes from the installed package, not from this paper. |
| 7 | Shrikumar, Greenside, Shcherbina, Kundaje (2016). Not just a black box: learning important features through propagating activation differences. arXiv:1605.01713. | README: "Gradient x input, a standard attribution baseline discussed in Shrikumar et al. (2016), the paper that introduced DeepLIFT". | README (Dataset/CSP/attribution bullet, references) | UNVERIFIED | The arXiv listing confirms id, title, authors and date (submitted 5 May 2016). Its title and abstract are about DeepLIFT. That the paper discusses gradient x input was not confirmed from anything read; the sentence is the author-approved wording. |

## 2. Cross-check of the reference list and in-text citations

- Every reference in the list is cited at least once in the text: rows 1-7 above each have a "Cited where" entry. Status
  **NOT CITED IN TEXT**: none.
- Every in-text citation is in the list. In-text citations found: Lawhern et al. (2018), Schirrmeister et al. (2017),
  Jayaram and Barachant (2018), Gramfort et al. (2013), Tangermann et al. (2012), Ramoser, Müller-Gerking and
  Pfurtscheller (2000), Shrikumar et al. (2016) in README; Lawhern et al. (2018), Ramoser et al. (2000) and Tangermann et
  al. (2012) in `viva_notes.md`. No in-text citation without a list entry was found in a keyword search of README.md and
  docs/ for "et al" and author names.
- **To verify and add if the author wants to cite braindecode and MOABB as software.** The identifiers below were read
  from the installed packages' METADATA files and were not checked online. They are not in the README reference list.
  - braindecode: the METADATA gives a software entry titled "Braindecode: toolbox for decoding raw electrophysiological brain
    data with deep learning models", publisher Zenodo, DOI 10.5281/zenodo.17699192, licence BSD-3-Clause, with Aristimunha
    as first author; it also asks users to cite Schirrmeister et al. (2017) (already in the README).
  - MOABB: the METADATA gives an APA entry "Mother of all BCI Benchmarks (MOABB)", Zenodo, DOI 10.5281/zenodo.10034223,
    year 2026, version 1.7.1 in that entry (the installed package is version 1.7.2), with Aristimunha as first author, and
    points to a citation guide at moabb.neurotechx.com/docs/cite.html (not opened).
  - MNE-Python: the METADATA shows a Zenodo DOI badge (10.5281/zenodo.592483); its citation guidance was not read. The
    README already cites Gramfort et al. (2013).
  No reference was added to the README.
- The README reference list now carries the comment "Details checked by the author against Google Scholar on:" with the
  date left blank for the author.

## 3. Sentences that state facts without a citation and are not results from this project's CSVs

Marked in the files with `[CITATION NEEDED]` (read from the files when this audit was written; the README markers listed first were removed afterwards, the others are still in place):
- `README.md`: the background sentences that carried this marker were reworded as general description ("commonly described as ...") and no marker remains in README.md.
- `docs/future_scope.md:9`: `docs/viva_notes.md`. It is not taken from any other plan. Techniques named here (filter-bank CSP, covariance-based alignment, domain-adaptation losses, integrated gradie...
- `docs/viva_notes.md:12`: information [CITATION NEEDED]. A classifier can learn to tell imagined movements apart from such EEG changes; how well it
- `docs/viva_notes.md:22`: given as reasons [CITATION NEEDED]. This project did not test those reasons. It only measures that accuracy differs between
- `docs/viva_notes.md:34`: commonly used for motor imagery because the sensorimotor rhythms lie there [CITATION NEEDED], and a band-pass filter limits
- `docs/viva_notes.md:35`: slow drifts below the band and high-frequency noise above it (general signal-processing background [CITATION NEEDED]). The
- `docs/viva_notes.md:40`: the cue. Skipping the first moments after the cue is commonly explained by the delay before imagery starts [CITATION NEEDED];
- `docs/viva_notes.md:46`: Z-scoring per channel is a common preprocessing step for neural networks [CITATION NEEDED]; this project did not compare it with training on unscaled data. If the mean an...
- `docs/viva_notes.md:109`: commonly used as a classical baseline [CITATION NEEDED]. This project uses MNE-Python's CSP for four classes. It has few

Unmarked statements of fact found by reading, which are not CSV results and have no citation (this list can miss sentences):

- README "What this project does": the sentences about EEG changes during motor imagery and about cross-subject transfer being difficult are worded as general description ("commonly described as ..."). They make no specific claim, have no citation and are not results of this project.

- `viva_notes.md` Q17 and `limitations.md` (BatchNorm bug): the mechanism, "the running statistics used at test time lag far
  behind the weights". The default value 0.01 is read from the installed braindecode source; the mechanism and the
  one-class behaviour come from the author's diagnostic, whose console output was not saved.
- `viva_notes.md` Q25 and `future_scope.md`: techniques named as future work (alignment methods, integrated gradients,
  occlusion, DeepLIFT, filter-bank CSP, domain-adaptation losses). The future-scope file carries one collective
  [CITATION NEEDED]; Q25 names them without one.
- `limitations.md`: "zeroing is itself an unusual input for the network" and "for a model at chance level [correctly
  classified trials] are mostly lucky guesses" are the author's reasoning, not cited or tested.
- `method_summary.md` and `viva_notes.md` Q7, Q8: definitions of leakage and z-scoring are general background.
- README "Setup on Windows": the statement that a plain `python` may be an MSYS2 interpreter comes from the author's own
  environment, not from a source.
- Statements about this project's own design (conditions, splits, hyperparameters) are facts about the code in this
  repository and are not "claims of fact" needing a citation, but the choices 4-38 Hz, the 0.5-2.5 s window and EEGNet come
  from the project specification (`AGENTS.md`), not from the literature.

## 4. Third-party libraries

Versions come from `requirements.txt`. Licences were read from each installed package's `METADATA` file in
`venv/Lib/site-packages/<package>.dist-info` (the `License-Expression` field if present, otherwise the `License` field,
otherwise the licence classifier), not from memory. The licence terms themselves are in the licence files shipped with
each package (for example `braindecode-2.0.0.dist-info/licenses/LICENSE.txt`); this table is a record of the metadata
fields, not legal advice. Where the metadata gives no licence name, that is stated. The "Used for" column lists what the
project's own code imports in a search of `src/`, `scripts/` and `tests/`; the direct dependencies are the ten packages named in the notes below the table.

| Package | Version | Licence (from METADATA) | Used for in this project |
|---|---|---|---|| aiohappyeyeballs | `2.7.1` | PSF-2.0 | not imported directly by project code (listed in requirements.txt) |
| aiohttp | `3.14.5` | Apache-2.0 AND MIT | not imported directly by project code (listed in requirements.txt) |
| aiosignal | `1.4.0` | Apache 2.0 | not imported directly by project code (listed in requirements.txt) |
| annotated-doc | `0.0.7` | MIT | not imported directly by project code (listed in requirements.txt) |
| annotated-types | `0.8.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| anyio | `4.16.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| array-api-compat | `1.16.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| array-api-extra | `0.11.5` | MIT | not imported directly by project code (listed in requirements.txt) |
| attrs | `26.1.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| boto3 | `1.44.6` | Apache-2.0 | not imported directly by project code (listed in requirements.txt) |
| botocore | `1.44.6` | Apache-2.0 | not imported directly by project code (listed in requirements.txt) |
| bracex | `3.2.3` | MIT | not imported directly by project code (listed in requirements.txt) |
| braindecode | `2.0.0` | BSD-3-Clause | braindecode.models.EEGNet |
| certifi | `2026.10.23` | MPL-2.0 | not imported directly by project code (listed in requirements.txt) |
| cffi | `2.1.1` | MIT-0 | not imported directly by project code (listed in requirements.txt) |
| charset-normalizer | `3.5.2` | MIT | not imported directly by project code (listed in requirements.txt) |
| cloudpickle | `3.1.3` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| colorama | `0.4.6` | classifier only: OSI Approved :: BSD License | not imported directly by project code (listed in requirements.txt) |
| contourpy | `1.4.0` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| coverage | `7.17.3` | Apache-2.0 | not imported directly by project code (listed in requirements.txt) |
| cycler | `0.12.1` | METADATA License field holds licence/copyright text only, no licence name; classifier: OSI Approved :: BSD License; 1 licence file(s) in dist-info | not imported directly by project code (listed in requirements.txt) |
| decorator | `5.3.1` | BSD-2-Clause | not imported directly by project code (listed in requirements.txt) |
| docstring-inheritance | `3.0.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| edfio | `0.4.18` | Apache-2.0 | not imported directly by project code (listed in requirements.txt) |
| EDFlib-Python | `1.0.8` | METADATA License field holds licence/copyright text only, no licence name; classifier: OSI Approved :: BSD License; 1 licence file(s) in dist-info | not imported directly by project code (listed in requirements.txt) |
| einops | `0.8.2` | MIT | not imported directly by project code (listed in requirements.txt) |
| filelock | `4.2.12` | MIT | not imported directly by project code (listed in requirements.txt) |
| fonttools | `4.68.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| frozenlist | `1.8.0` | Apache-2.0 | not imported directly by project code (listed in requirements.txt) |
| fsspec | `2026.9.0` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| h11 | `0.16.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| h5py | `3.16.0` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| httpcore | `1.0.9` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| httpx | `0.28.1` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| idna | `3.20` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| iniconfig | `2.3.1` | MIT | not imported directly by project code (listed in requirements.txt) |
| Jinja2 | `3.1.6` | classifier only: OSI Approved :: BSD License | not imported directly by project code (listed in requirements.txt) |
| jmespath | `1.1.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| joblib | `1.6.0` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| kiwisolver | `1.5.1` | METADATA License field holds licence/copyright text only, no licence name; classifier: OSI Approved :: BSD License; 1 licence file(s) in dist-info | not imported directly by project code (listed in requirements.txt) |
| lazy-loader | `0.6` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| markdown-it-py | `4.3.0` | classifier only: OSI Approved :: MIT License | not imported directly by project code (listed in requirements.txt) |
| MarkupSafe | `3.0.4` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| matplotlib | `3.11.2` | METADATA License field holds licence/copyright text only, no licence name; classifier: none; 1 licence file(s) in dist-info | pyplot, ticker (FixedLocator, ScalarFormatter) |
| mdurl | `0.1.2` | classifier only: OSI Approved :: MIT License | not imported directly by project code (listed in requirements.txt) |
| memory-profiler | `0.61.0` | BSD | not imported directly by project code (listed in requirements.txt) |
| mne | `1.13.2` | BSD-3-Clause | mne.decoding.CSP, mne.viz.plot_topomap, mne.create_info, mne.channels.make_standard_montage, mne.set_log_level |
| mne-bids | `0.20.0` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| moabb | `1.7.2` | BSD-3-Clause | moabb.datasets.BNCI2014_001, moabb.paradigms.MotorImagery |
| mpmath | `1.3.0` | BSD | not imported directly by project code (listed in requirements.txt) |
| multidict | `7.2.1` | Apache-2.0 | not imported directly by project code (listed in requirements.txt) |
| narwhals | `2.29.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| nemar-py | `0.3.3` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| networkx | `3.7` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| numpy | `2.5.5` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | arrays, random.default_rng, savez |
| packaging | `26.3` | Apache-2.0 OR BSD-2-Clause | not imported directly by project code (listed in requirements.txt) |
| pandas | `3.1.1` | BSD-3-Clause | DataFrame, read_csv, to_csv |
| pillow | `13.0.0` | MIT-CMU | not imported directly by project code (listed in requirements.txt) |
| platformdirs | `4.14.7` | MIT | not imported directly by project code (listed in requirements.txt) |
| pluggy | `1.7.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| pooch | `1.9.0` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| propcache | `0.5.4` | Apache-2.0 | not imported directly by project code (listed in requirements.txt) |
| psutil | `7.2.2` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| pybv | `0.8.1` | BSD 3-Clause License | not imported directly by project code (listed in requirements.txt) |
| pycountry | `26.2.16` | LGPL-2.1-only | not imported directly by project code (listed in requirements.txt) |
| pycparser | `3.12` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| pydantic | `2.14.4` | MIT | not imported directly by project code (listed in requirements.txt) |
| pydantic_core | `2.50.5` | MIT | not imported directly by project code (listed in requirements.txt) |
| Pygments | `2.21.0` | BSD-2-Clause | not imported directly by project code (listed in requirements.txt) |
| pymatreader | `1.3.2` | BSD-2-Clause | not imported directly by project code (listed in requirements.txt) |
| pyparsing | `3.3.3` | MIT | not imported directly by project code (listed in requirements.txt) |
| pyriemann | `0.12` | BSD (3-clause) | not imported directly by project code (listed in requirements.txt) |
| pytest | `9.2.0` | MIT | test runner, fixtures, parametrize, skip |
| python-dateutil | `2.9.0.post0` | Dual License | not imported directly by project code (listed in requirements.txt) |
| PyYAML | `6.0.3` | MIT | not imported directly by project code (listed in requirements.txt) |
| remotezip | `0.12.6` | MIT | not imported directly by project code (listed in requirements.txt) |
| requests | `2.34.2` | Apache-2.0 | not imported directly by project code (listed in requirements.txt) |
| rich | `15.0.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| s3transfer | `0.19.3` | Apache License 2.0 | not imported directly by project code (listed in requirements.txt) |
| scikit-learn | `1.9.1` | BSD-3-Clause | LinearDiscriminantAnalysis, make_pipeline, accuracy_score, cohen_kappa_score, train_test_split |
| scipy | `1.18.1` | METADATA License field holds licence/copyright text only, no licence name; classifier: none; 1 licence file(s) in dist-info | scipy.stats.wilcoxon |
| seaborn | `0.13.2` | classifier only: OSI Approved :: BSD License | not imported directly by project code (listed in requirements.txt) |
| setuptools | `84.2.1` | MIT | not imported directly by project code (listed in requirements.txt) |
| shellingham | `1.5.4` | ISC License | not imported directly by project code (listed in requirements.txt) |
| six | `1.17.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| skorch | `1.4.0` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| soundfile | `0.14.0` | BSD 3-Clause License | not imported directly by project code (listed in requirements.txt) |
| sympy | `1.14.0` | BSD | not imported directly by project code (listed in requirements.txt) |
| tabulate | `0.10.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| threadpoolctl | `3.8.0` | BSD-3-Clause | not imported directly by project code (listed in requirements.txt) |
| torch | `2.15.0` | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | torch tensors and nn modules, torch.optim.Adam, nn.CrossEntropyLoss, torch.autograd.grad, DataLoader/TensorDataset, torch.save/torch.load |
| torchaudio | `2.11.1` | classifier only: OSI Approved :: BSD License | not imported directly by project code (listed in requirements.txt) |
| torchinfo | `1.8.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| tqdm | `4.70.1` | MPL-2.0 AND MIT | not imported directly by project code (listed in requirements.txt) |
| typer | `0.29.2` | MIT | not imported directly by project code (listed in requirements.txt) |
| typing-inspection | `0.4.5` | MIT | not imported directly by project code (listed in requirements.txt) |
| typing_extensions | `4.16.0` | PSF-2.0 | not imported directly by project code (listed in requirements.txt) |
| tzdata | `2026.6` | Apache-2.0 | not imported directly by project code (listed in requirements.txt) |
| urllib3 | `2.8.0` | MIT | not imported directly by project code (listed in requirements.txt) |
| wcmatch | `12.0.3` | MIT | not imported directly by project code (listed in requirements.txt) |
| wfdb | `4.3.1` | MIT License | not imported directly by project code (listed in requirements.txt) |
| xmltodict | `1.0.4` | MIT | not imported directly by project code (listed in requirements.txt) |
| yarl | `1.25.1` | Apache-2.0 | not imported directly by project code (listed in requirements.txt) |

Notes:
- The direct dependencies are the ten packages that the project's own code imports: braindecode, moabb, mne, torch, numpy,
  pandas, scikit-learn, scipy, matplotlib and pytest. The rows are in the order of requirements.txt, not grouped. `seaborn`, `tqdm` and `captum` were named in the
  project specification but are not imported by any project file in the search (captum is not installed at all).
- Packages whose METADATA gave no licence name: cycler, EDFlib-Python, kiwisolver, matplotlib, scipy.
- `torch` and `numpy` list several licences because they bundle third-party components.
- The repository itself has no `LICENSE` file, so no licence is stated for the project's own code. The author should
  choose one.
- braindecode and MOABB ask to be cited as software (Zenodo DOIs in their METADATA, see section 2). Those software
  citations are not in the README reference list.
## 5. Code that might be copied or adapted from outside

Method: a keyword search of every `.py` file under `src/`, `scripts/` and `tests/` for "adapted", "based on", "taken
from", "copied", "borrowed", "inspired", "stackoverflow", "tutorial", "snippet", "gist", "github", "credit", "see also",
"reference:", "following the", "as described", "official", "example from", for URLs (`http://`, `https://`, `www.`), and
for author or year citations ("et al", "(19xx)", "(20xx)", "paper", author names). A keyword search can only find what the
code says about itself; it cannot show that code is original.

| Search | Result |
|---|---|
| Keywords for adapted or copied code | 2 lines: `scripts/analyze.py:276` ("GitHub-style markdown table (no tabulate dependency)", a description of the output format) and `scripts/analyze.py:519` (a sentence about the first summary output). Neither says that code came from elsewhere. |
| URLs in code | not found in a keyword search |
| Author or year citations in code | not found in a keyword search |

What to attribute, in my judgement (the author decides):
- `docs/EEGNet_API.md` was deleted at the author's decision, after a search found no link to it or import of it outside this audit. Before deletion, a 4-word overlap check against the installed braindecode `eegnet.py` had found 13 lines of it whose wording matched that file's parameter descriptions, and it contained values (`n_times=500`, F2=16 called a default) that did not match the project's code or braindecode's defaults. The file no longer exists in the repository.
- `src/models.py` uses the private class `torch.nn.modules.batchnorm._BatchNorm` in an `isinstance` loop. This is a
  common PyTorch idiom; no source for it was found in the repository.
- `scripts/baseline_csp_lda.py` (`make_pipeline(CSP(...), LinearDiscriminantAnalysis())`) and `scripts/explain.py`
  (`make_standard_montage`, `plot_topomap`) use standard library calls whose usage follows each library's documented
  interface. No tutorial text was found in them by keyword. If any block was written from an MNE or scikit-learn
  tutorial, say so in the README.
- `src/attribution.py`: the gradient x input idea is credited in the README to Shrikumar et al. (2016) with the caveat in
  section 1.
- `scripts/check_model.py`, `scripts/debug_condition_a.py` and `scripts/diagnose_a.py` are development helpers. Their
  origin cannot be established from their text; the keyword search found nothing. Do not describe them as original or as
  copied without checking.

## 6. Unquoted wording from papers or documentation

Method: after the wording edits, every line of `README.md` and `docs/*.md` was compared by word sequences (6 words) with
the installed source of braindecode's `eegnet.py`, MNE's `csp.py` and `topomap.py`, MOABB's `bnci_2014.py`, and the
abstracts or snippets of the cited papers that were shown in search results. Only text I could read was compared; the
bodies of the papers were not available, so a copied sentence from a paper body would not be found.

- Matches that are the bibliographic references themselves (README reference list: titles, author lists, journal
  names): 6 lines. These are citations, not copied prose.
- `docs/viva_notes.md`: "left hand right hand both feet" (a list of the four classes, as in the MOABB description) and
  one 5-word match with the EEGNet abstract snippet (in Q4). The Q4 sentence was reworded after the first check, and a re-run
  of the 5- and 6-word comparison against the EEGNet abstract snippet and braindecode's EEGNet source found no overlap in
  that file.
- `docs/method_summary.md`: the list of sensorimotor channel names also appears in the MOABB source's channel list; that is
  a list of electrode names, not prose.
- Text inside double quotation marks in README and docs: only shell commands and two phrases in
  `docs/future_scope.md` (`"should be tried"`, `"what would you do with more time"`, which are the author's own phrases). No
  quoted passage from a paper was found.
- Result: no sentence was found in a keyword/overlap check that reproduces a paper or documentation passage without
  quotation marks. Because bodies of papers were not read, this is "not found in the check", not a guarantee.

## 7. Figures: scripts that produced them

All 17 image files in `figures/` at the time of writing, with the script and line that writes them (found by searching
`scripts/` for the file names or the name patterns) and the file's last-write time. None is a copy of a paper figure as far
as the repository shows: each is written by `plt.savefig` in a project script. The images themselves were not inspected for
this audit.

| Figure file(s) | Script (line) | Output written by |
|---|---|---|
| `accuracy_vs_k.png`, `per_subject_bars.png` | `scripts/analyze.py` (562-565; `plt.savefig` at 333, 358) | `analyze.py`, 2026-11-21 16:45 |
| `confusion_matrix_B.png`, `confusion_matrix_C_k32.png`, `confusion_matrix_D_long_k32.png` | `scripts/analyze.py` (name patterns at 364-369; `savefig` at 406) | `analyze.py`, 2026-11-21 16:45 |
| `channel_importance_B_vs_C.png`, `topomap_B_vs_C.png`, `channel_importance_by_subject.png`, `channel_importance_by_subject_B.png`, `temporal_importance_B_vs_C.png` | `scripts/explain.py` (name patterns at 64-68; `savefig` at 296, 314, 352, 384) | `explain.py`, 2026-11-21 17:43 |
| the same five names with `_smoke` before `.png` | `scripts/explain.py` (the `{suffix}` in lines 64-68) | `explain.py --smoke_test`, 2026-11-21 17:32 |
| `smoke_test_condition_b.png` | `scripts/run_condition_b.py` (196; `savefig` at 87) | `run_condition_b.py --smoke_test`, 2026-11-20 21:45 |
| `smoke_test_subject1.png` | `scripts/run_condition_a.py` (161-162) | `run_condition_a.py --smoke_test`, 2026-11-20 11:59 |

## 8. What the author still has to do

- Check every reference against Google Scholar and fill in the date in the README comment.
- Decide on the [CITATION NEEDED] markers listed in section 3: add a reference you have read, or remove or soften the
  sentence.
- Decide whether to add a project `LICENSE` (none was added).
- Verify, and add if you want to cite them as software, the braindecode and MOABB identifiers listed in section 2.
- Check the Shrikumar et al. (2016) fit with the README sentence.
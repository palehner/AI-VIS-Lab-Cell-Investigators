# AI Interaction Record – Phase II

**Group name:** Cell Investigators  
**Pair:** Ioannis Laskos (12440903), Paul Lehner (12145051)  
**Model:** Cellpose3 (denoise_cyto3, deblur_cyto3, cyto3)  
**Dataset:** the 30 images of Phase I (test_poisson.npz)  
**GenAI tool used:** Claude Code  
**Code:** `code/phase2/ai-aided-pair/` (`p2lib.py`, `extract.py`, `analysis.py`, `plots.py`, `phase2.ipynb`)  

---
## 1. General Setup

### Working with Claude Code

- **Tool:** Claude Code (agent in the terminal, with read and write access to the project folder)
- **Phase II step:** Setup (before any analysis)
- **Goal:** Let the AI read our Phase I code and results directly, so it can reuse the data loading, augmentations and error classes without us copying them into a chat.
- **What was set up:** The Phase I folder (`../phase1`) was next to the Phase II folder, so Claude Code could read the Phase I notebook, code and cached masks. All heavy results are written to a local cache (`cache/`, one file per image, about 230 MB, not in the repository).

#### 1.1 Working rules

- Claude first had to explain its plan before writing code (Prompt 1).
- The same 30 images, augmentations and error classes as in Phase I, so both phases can be compared directly (Prompt 2).
- Everything in Cellpose except the hook stays the original code (Prompt 3).

## 2. Interaction Entries

### Entry 1 – Research question and plan

- **Date / tool:** 2026-11-30 / Claude Code
- **Phase II step:** Hypothesis generation / experiment design
- **Goal:** Find out whether the lost accuracy on noisy and blurred images comes from information that is really lost in the image, or from a model that fails to use information that is still there.
- **Prompt (original):**
  ```text
  read the project in folder ../phase1 to get familiar with the model we use (cellpose3, cyto3 + denoise_cyto3,
  the 30 images from test_poisson.npz, the augmentations and the error classes matched / missed / merged / split).
  in the second phase we should dig deeper into the model to understand what is the reason the model does not
  understand the degraded images. [...]
  i am interested in whether the lost accuracy on the noisy and blurred images is because the information was
  really lost in the image, or the information is still there and the model just fails to use it. do you have an
  idea how to measure that effectively?
  do not write code yet, first tell me what you found in phase1 and how you would do it.

  Follow-up:
  ok. lets focus on three questions:
  1. output: is a lost cell a problem of the network output or only of the mask creation after the network
     (cellprob threshold, flow check)?
  2. representation: what happens to the encoder activations of a degraded image? is the information about the
     cells gone, or is it still there but in a form the decoder does not expect?
  3. cause: which encoder stage is responsible? test this with activation patching.
  use the same 30 images, the same augmentations and the same error classes as in phase 1, so we can compare the
  two phases directly.
  ```
- **AI output (summary):** Claude summarised Phase I and proposed to record the activations inside cyto3 and compare clean and degraded runs. It suggested linear probes to test whether the cell information is still readable, and activation patching (swapping clean and degraded activations) to find the responsible stage, instead of the Grad-CAM we had planned.
- **Our evaluation:** We narrowed the proposal down to three questions (output, representation, cause) and fixed the data to the Phase I setup.
- **Decision:** refined with follow-up prompt
- **Why:** The three questions became the structure of the whole Phase II notebook.
- **Effect on subsequent analysis:** Activation patching became the main causal experiment.

---

### Entry 2 – Shared library and activation hook (`p2lib.py`)

- **Date / tool:** 2026-11-30 / Claude Code
- **Phase II step:** Pipeline / model instrumentation
- **Goal:** Record the encoder activations of cyto3 and replace them with those of another run, without changing the rest of Cellpose.
- **Prompt (original):**
  ```text
  create p2lib.py with the shared code for phase 2. take the data loading, augmentations and cell classification
  from phase 1 unchanged. then add a hook into cellpose that lets us record the encoder activations of the cyto3
  network and replace them with the activations of another run (e.g. clean activations in the noisy run).
  everything else in cellpose (tiling, flows, mask creation) should stay the original code. also add a small cache
  so the heavy results are saved to disk.

  Follow-up: run it on 3 images
  ```
- **AI output (summary):** `p2lib.py` with the Phase I loading, augmentations and error classes, a hook on Cellpose's internal forward function that records or replaces the four encoder stages and the style vector, and a disk cache.
- **Our evaluation:** The hooked pipeline gives exactly the same masks as Phase I: 6 of 6 variants identical on every one of the 30 images (checked in every run of `extract.py`). `check_reproduction.py` also tests two controls of the patching: patching a run with its own activations must change nothing, and patching all sites with clean activations must give exactly the clean result.
- **Decision:** accepted
- **Why:** Identical masks show that the hook does not change the model.
- **Effect on subsequent analysis:** Basis for all experiments of Phase II.

---

### Entry 3 – Heavy computation (`extract.py`)

- **Date / tool:** 2026-11-30 / Claude Code
- **Phase II step:** Experiment pipeline
- **Goal:** Compute everything needed for the three questions once, and store it per image.
- **Prompt (original):**
  ```text
  good. now write extract.py for the heavy part, with one cache file per image so it can be stopped and continued,
  and a worker pool to run images in parallel.
  for every image run clean, noise and blur, each without restoration and with denoise_cyto3, and blur also with
  deblur_cyto3. for every run store:
  - the error class of every cell and the ap, like in phase 1
  - what the network predicts inside each cell (cellprob and flow)
  - the encoder activations of all 4 stages at sampled pixels (cell boundary, cell interior, background)
  - the masks with looser thresholds, to see if the mask creation is the problem
  - activation patching for noise and blur on every stage and the style vector: heal (degraded run with clean
    activations) and corrupt (clean run with degraded activations)
  print one line per finished image.
  ```
- **AI output (summary):** `extract.py` with 7 input variants (clean, clean+denoise, noise, noise+denoise, blur, blur+denoise, blur+deblur), sampled activations with a clean partner for every degraded one, the threshold test and patching in both directions. It also added a held-out split with the remaining images.
- **Our evaluation:** deblur_cyto3 was included as a control, to see whether a restoration model made for blur behaves differently from the denoiser. The held-out split was later not used (see Entry 4).
- **Decision:** accepted
- **Why:** The deblur variant turned out to be one of the main results (only the matching restoration model brings the cells back).
- **Effect on subsequent analysis:** All numbers in the notebook come from this cache.

---

### Entry 4 – Running the extraction

- **Date / tool:** 2026-11-30 to 2026-12-09 / Claude Code
- **Phase II step:** Computation
- **Goal:** Run `extract.py` on all 30 images.
- **Prompt (original):**
  ```text
  how long will it approximately take? start it with 4 workers in the background and write the output to
  extract_phase1.log

  Follow-up: the run stopped. restart it the images that are already in the cache should be skipped
  ```
- **AI output (summary):** Claude estimated the run time, started it in the background and restarted it after it stopped. Images already in the cache were skipped.
- **Our evaluation:** The run stopped twice (after 10 and after 20 images) and needed three runs in total, about 30 to 40 minutes per 10 images on CPU. The cache design made restarting cheap.
- **Decision:** accepted
- **Effect on subsequent analysis:** The held-out run was not done because of the run time.

---

### Entry 5 – Statistics (`analysis.py`)

- **Date / tool:** 2026-12-04 / Claude Code
- **Phase II step:** Analysis
- **Goal:** Compute the main numbers from the cache and describe what they show.
- **Prompt (original):**
  ```text
  the extraction is done. compute the main numbers with analysis.py and tell me the observations
  ```
- **AI output (summary):** `analysis.py` with the AP table, the network output inside lost cells, the threshold test, PCA and drift of the activations, linear probes per stage (frozen on clean, refitted on degraded), and the healed share of lost cells per patching site, with bootstrap confidence intervals.
- **Our evaluation:** The AP values agree with the per-image lines in the extraction logs, and the masks are identical to Phase I (Entry 2).
- **Decision:** accepted
- **Effect on subsequent analysis:** Main findings: the error is inside the network, not in the mask creation; the deep encoder still holds the cells; patching the deep stages and the style vector heals about 90 % of the lost cells.

---

### Entry 6 – Notebook and conclusion (`phase2.ipynb`, `plots.py`)

- **Date / tool:** 2026-12-09 / Claude Code
- **Phase II step:** Visualization / write-up
- **Goal:** Collect all findings in one notebook.
- **Prompt (original):**
  ```text
  create phase2.ipynb. insert all findings in this notebook

  Follow-up:
  write the conclusion of the notebook with the numbers from analysis.py (behaviour, network not mask creation,
  representation, cause, restoration). the held-out run was not done, say that.
  ```
- **AI output (summary):** `phase2.ipynb` with one section per question, the figures in `plots.py`, and a conclusion with the numbers from `analysis.py`.
- **Our evaluation:** The conclusion states that the held-out run was not done, so the results are not claimed for unseen images.
- **Decision:** refined with follow-up prompt
- **Why:** The limitation had to be stated explicitly in the conclusion.

---

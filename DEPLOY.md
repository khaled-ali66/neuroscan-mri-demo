# Deploying this folder

The folder is a complete app: `app.py`, `requirements.txt`, `checkpoints/` with both
model files, and this README. It needs no data download and no GitHub access at
runtime.

Pick one of the three routes below. All of them run the same `app.py`.

## A. Hugging Face Space (Streamlit)

Needs a Hugging Face account, and per Hugging Face's current docs a **paid plan**
(PRO, $9/month) to create a Space that runs compute. Free accounts can only host
up to two Gradio Spaces on the ZeroGPU tier.

1. Sign in at https://huggingface.co/join.
2. Go to https://huggingface.co/new-space, pick a name, choose **Streamlit** as the
   SDK, CPU Basic hardware, and public visibility.
3. Add the files. Either drag them into the Space's "Files" tab (keep the
   `checkpoints/` folder name exactly), or use git:

   Note on the classifier: `checkpoints/neuroscan_cls.keras` is 35 MB, over the
   25 MiB cap some web uploaders enforce. If a UI refuses it, upload
   `neuroscan_cls.keras.part1` and `.part2` instead and leave the whole file out;
   `ckpt.py` joins them at startup. Verified: the join is byte-identical to the
   original and the predictions match exactly. `neuroscan_seg.keras` is 4 MB and
   uploads normally.

   ```bash
   git clone https://huggingface.co/spaces/<your-username>/<space-name>
   cp -r app.py requirements.txt README.md checkpoints <your-username>-<space-name>/
   cd <space-name> && git add -A && git commit -m "NeuroScan demo" && git push
   ```

   The 35 MB classifier is over the plain-git limit, so git stores it through LFS
   automatically. The web uploader does the same.

4. Watch the build log. It installs the pinned requirements, which takes a few
   minutes on first build, then serves on port 8501.
5. The app is at `https://<your-username>-<space-name>.hf.space`.

Do not add `sdk_version` to the README header. Leaving it out lets Hugging Face use
its supported Streamlit build; the exact Streamlit version comes from
`requirements.txt`. Do keep `python_version: "3.12"`, because `keras==3.13.2`
requires Python 3.11 or newer.

If the build log says `keras==3.13.2` has no matching distribution, the Space ran on
an older Python despite the header. Fix it by switching that Space to the Docker SDK
and building from `python:3.12-slim` with the same `requirements.txt`; nothing in
`app.py` changes.

## B. Streamlit Community Cloud (free)

Needs a GitHub account. No code changes.

1. Push this folder to a GitHub repository (public or private).
2. Go to https://share.streamlit.io, sign in with GitHub, click **New app**.
3. Pick the repository, branch, and `app.py` as the main file path.
4. Deploy. The 35 MB checkpoint is under GitHub's 100 MB file limit, so a normal
   `git push` works.

## C. Run it locally (free)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. First run loads both models in about 3 seconds on
a laptop CPU and needs roughly 700 MB of RAM.

## Checking it works

Upload any brain MRI slice as JPG or PNG. You should see a class, a confidence
percentage, four probability bars, a Grad-CAM overlay, and the segmentation panel.
Upload a colour photo and it should refuse with an MRI-likeness score.

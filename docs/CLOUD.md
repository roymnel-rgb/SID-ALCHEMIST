# Cloud engines (free Hugging Face ZeroGPU)

Runs SheetSage2, MuScriptor and Mel-Band RoFormer on a private Space in your own account.
The song is uploaded there. Free accounts get about 5 GPU minutes a day; no card is needed.

1. Create the private Space `<your name>/sid-alchemist-engines` (Gradio) from the files in
   `sidalchemist/cloud_space/`, plus `sidalchemist/{__init__,engines,paths,audio,model}.py`
   in a `sidalchemist/` folder.
2. In its Settings choose ZeroGPU hardware and add a secret `HF_TOKEN` (read access).
3. On your computer: `hf auth login`, then choose **Cloud** in the engine box.

If the Space fails or the quota is used up, the built-in methods are used and you are told why.

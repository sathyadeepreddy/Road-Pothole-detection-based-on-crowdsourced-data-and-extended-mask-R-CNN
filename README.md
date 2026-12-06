---
title: PotholeAI
emoji: 🚧
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
pinned: false
---

# PotholeAI

A browser-based road surface inspector by **Punnam Sathyadeep Reddy**. Try the Bengaluru field photograph, a road photo from your device, or a short dashcam clip. The inspector shows candidate potholes, confidence scores and downloadable annotations.

[Open the Hugging Face demo](https://huggingface.co/spaces/sathyadeepreddy/potholeai-sathyadeepreddy)

![Bengaluru road surface used in the interactive example](assets/bengaluru.jpg)

## The detector

The deployed detector uses the project's **YOLOv8** model. ONNX Runtime Web loads on the first inspection and runs inference on the visitor's device. Images are resized with padding to 640 × 640, converted to normalized RGB, filtered by confidence and deduplicated by non-maximum suppression. Results use coordinates in the original image or sampled frame.

The reference photograph shows one selected prediction from the deployed checkpoint. Running the photograph in the inspector shows all regions above the chosen threshold. Video totals count frame-level predictions and may include repeat sightings. The demo does not measure pothole depth or grade road safety.

## Run locally

Use Python 3 to serve this directory. Download the same ONNX export as the Space into the repository root, alongside index.html. In Windows PowerShell use curl.exe for the first command.

```sh
curl -fL https://huggingface.co/spaces/sathyadeepreddy/potholeai-sathyadeepreddy/resolve/2c7ad79eb586400e6c9597147e74e6fbb4e5a8a9/best.onnx -o best.onnx
python -m http.server 8000
```

Open http://localhost:8000. The ONNX export has SHA-256 `6529fe61218ffd350dc0a55ed9ced0b76723712985b8aafd8efd27ba752723f9`. The app fetches ONNX Runtime Web 1.20.1 from jsDelivr. The uploaded media and inference results stay in the browser.

## Update the existing Hugging Face Space

Open the Space's **Files** tab. Upload **index.html**, **style.css**, **app.js**, **detector.js**, and the entire **assets** directory at the root. Preserve the folder name. Commit the files to main in one change. Keep the existing **best.onnx** and static Space configuration. When the Space finishes rebuilding, open the App tab, run the sample and try downloading the report.

## Repository guide

| File | Purpose |
| --- | --- |
| index.html, style.css | Landing page, inspector and responsive layout |
| app.js | Media selection, local image and video analysis, result review and export |
| detector.js | ONNX loading, preprocessing, inference and annotation |
| assets/ | Reference photograph, Geist font and license, project mark |
| best.pt | Original training checkpoint |
| app.py, requirements.txt, Accuracy.txt | Historical Python prototype and project notes |

The historical requirements file contains workstation setup notes. The web demo runs without Python dependencies. The repository name reflects the original project title. The deployed detector and supplied checkpoint use YOLOv8.

## Credits

The sample is cropped from [Potholes in Bengaluru road](https://commons.wikimedia.org/wiki/File:Potholes_in_Bengaluru_road.jpg), released under CC0. Geist is distributed under the [SIL Open Font License](assets/OFL.txt).

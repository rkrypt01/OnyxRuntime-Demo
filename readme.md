
# ONNX Runtime Demo

A minimal web dashboard for running client-side image classification using ONNX Runtime Web. This project demonstrates both manual single-image inference and batch processing using a local dataset.

## Installation

1.  **Clone or download** this repository.
2.  Open your terminal in the project folder.
3.  Install dependencies:
    ```bash
    npm install
    ```

## Setup 

Before running, you must add the model and dataset files to the `public` folder.

### 1. Model Setup
Download the MobileNet V2 ONNX model and place it in the `public` folder.
* **Filename:** `mobilenetv2.onnx` (Ensure the name matches exactly).
* **Location:** `./public/mobilenetv2.onnx`

### 2. Dataset Setup
Create a folder named `dataset` inside `public` and populate it with images.
* **Location:** `./public/dataset/`
* **Naming Convention:** Images must be named sequentially: `image_1.jpg`, `image_2.jpg`, ..., `image_2000.jpg`.


## Running the Project

1. Start the development server:
```bash
npm run dev

```


2. Control-click the URL shown in the terminal (usually `http://localhost:5173`).

## Usage

* **Manual Inference:** Upload a single image file to classify it immediately.
* **Batch Test:** Enter a number (10-100) and click "Run Batch" to simulate processing random images from your dataset folder.

```

```
# Tacotron 2 Implementation for LJSpeech

This repository contains a PyTorch implementation of Tacotron 2, a neural network architecture for speech synthesis. The model is designed to generate Mel spectrograms from text, which can then be converted to audio using a vocoder (e.g., Griffin-Lim).

## Project Structure

- `model.py`: Core architecture of Tacotron 2 (Encoder, Local Sensitive Attention, Decoder, PostNet).
- `dataset.py`: Data loading and Mel spectrogram conversion logic.
- `tokenizer.py`: Character-level tokenization for input text.
- `prep_splits.py`: Script to prepare LJSpeech metadata and split into train/val/test sets.
- `train.py`: Training script using Hugging Face `accelerate` for distributed training.
- `run.sh`: Shell script to launch the training process with recommended parameters.
- `inference.py`: Standalone script for generating speech from text.

## Setup

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd Tacotron2
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Prepare the dataset**:
    Download the LJSpeech-1.1 dataset and extract it. Then run:
    ```bash
    python prep_splits.py --path_to_ljspeech /path/to/LJSpeech-1.1 --path_to_save data/
    ```

## Training

Launch training using the provided shell script:
```bash
bash run.sh
```

Alternatively, use `accelerate launch train.py` for more control over distributed training settings.

## Inference

Generate audio from text using a trained checkpoint:
```bash
python inference.py --checkpoint /path/to/checkpoint --text "Hello, how are you today?" --output wave_output.wav
```

## Acknowledgments
- Based on the original Tacotron 2 paper: [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions](https://arxiv.org/abs/1712.05884).
- Dataset: [LJSpeech-1.1](https://keithito.com/LJ-Speech-Dataset/).

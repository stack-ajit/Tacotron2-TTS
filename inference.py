import torch
import argparse
import os
from model import Tacotron2, Tacotron2Config
from tokenizer import Tokenizer
from dataset import AudioMelConversions
import scipy.io.wavfile as wavfile

def load_model(checkpoint_path, device):
    tokenizer = Tokenizer()
    config = Tacotron2Config(num_chars=tokenizer.vocab_size)
    model = Tacotron2(config)
    
    # Load state dict
    state_dict = torch.load(checkpoint_path, map_location=device)
    # If the checkpoint was saved using accelerate, it might be nested
    if "model" in state_dict:
        state_dict = state_dict["model"]
    
    # Extract weights if needed (handle possible module prefix from DDP)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model, tokenizer

@torch.inference_mode()
def synthesize(model, tokenizer, text, device, max_steps=1000):
    sequence = tokenizer.encode(text).to(device)
    mel_postnet_out, _ = model.inference(sequence, max_decode_steps=max_steps)
    return mel_postnet_out

def main():
    parser = argparse.ArgumentParser(description="Generate audio from text using Tacotron 2")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the model checkpoint")
    parser.add_argument("--text", type=str, required=True, help="Text to synthesize")
    parser.add_argument("--output", type=str, default="output.wav", help="Path to save the output .wav file")
    parser.add_argument("--max_steps", type=int, default=1000, help="Maximum decoder steps")
    parser.add_argument("--sampling_rate", type=int, default=22050, help="Target sampling rate")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading model...")
    model, tokenizer = load_model(args.checkpoint, device)
    
    print(f"Synthesizing: '{args.text}'")
    mel_output = synthesize(model, tokenizer, args.text, device, args.max_steps)
    
    print("Converting Mel to Audio...")
    # Using default parameters from dataset.py's AudioMelConversions
    audio_proc = AudioMelConversions(sampling_rate=args.sampling_rate)
    audio = audio_proc.mel2audio(mel_output.squeeze(0).T, do_denorm=True)
    
    print(f"Saving to {args.output}")
    wavfile.write(args.output, args.sampling_rate, audio)
    print("Done!")

if __name__ == "__main__":
    main()

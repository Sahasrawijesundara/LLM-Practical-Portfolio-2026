 Lab 03 - Tiny Transformer

 Description

This lab focuses on developing a Tiny Transformer Language Model using Python and PyTorch. The TinyStories dataset from Hugging Face was used to train a small character-level language model. The main objective was to understand the Transformer architecture, train the model, evaluate its performance, and generate stories using a starting prompt.

 Objectives

- Load and explore the TinyStories dataset.
- Perform character-level text preprocessing.
- Prepare input and target sequences for training.
- Implement a Transformer architecture using PyTorch.
- Train the model and monitor training and validation loss.
- Evaluate the model using validation loss and perplexity.
- Generate stories using a starting prompt.
- Experiment with different model configurations.
- Save the trained model.
- Build a Gradio-based story generation interface.

 Tools and Technologies

- Python
- Google Colab
- PyTorch
- Hugging Face Datasets
- Matplotlib
- Gradio

 Summary

In this practical, a Tiny Transformer Language Model was implemented and trained using the TinyStories dataset. Character-level tokenization was used to prepare the text data for training. The Transformer architecture included token embeddings, positional embeddings, masked multi-head self-attention, feed-forward layers, residual connections, and layer normalization.

The model was trained for 3,000 iterations, and its training and validation losses were monitored. The final validation loss was 1.1594, with a perplexity of 3.19. Different model configurations were also tested to observe their impact on training and story generation.

Finally, the trained model was saved, and a Gradio interface was created to generate stories from user-provided prompts.

 Results

The model successfully completed the training process and generated stories using the prompt "Once upon a time". Training and validation loss curves, evaluation results, generated stories, and experimental outputs were obtained.

 Conclusion

This practical provided hands-on experience in building and training a small Transformer language model. It helped develop an understanding of self-attention, text generation, model evaluation, and the effects of changing model configurations.

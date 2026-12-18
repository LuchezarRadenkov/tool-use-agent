# Unsupervised deep learning: autoencoders and GANs

## Autoencoders
An autoencoder is a neural network trained to reconstruct its own input. It has two parts: an encoder that compresses the input into a low-dimensional latent representation (the bottleneck), and a decoder that reconstructs the input from that code. The loss is the reconstruction error, typically mean squared error or binary cross-entropy for pixel values in [0, 1]. Because no labels are needed, this is unsupervised (or self-supervised) learning.

Uses of autoencoders:
- Dimensionality reduction – a non-linear alternative to PCA.
- Denoising – a denoising autoencoder receives a corrupted input (e.g. with Gaussian noise) and learns to output the clean version.
- Anomaly detection – the model is trained on normal data only; inputs with a high reconstruction error are flagged as anomalies (e.g. fraudulent transactions or defective parts).
- Pretraining and feature learning.

## Variational autoencoders (VAE)
A VAE makes the latent space continuous and structured. The encoder outputs a mean and a variance for each latent dimension, and a latent vector is sampled from that distribution using the reparameterization trick (z = mu + sigma * epsilon) so gradients can flow. The loss adds a KL-divergence term that keeps the latent distribution close to a standard normal. After training, sampling random latent vectors and decoding them generates new data.

## Generative adversarial networks (GANs)
A GAN (Goodfellow et al., 2014) trains two networks against each other:
- The generator takes random noise and produces fake samples.
- The discriminator receives real and fake samples and predicts which are real.
The generator tries to fool the discriminator, the discriminator tries not to be fooled – a minimax game. Training alternates: one step updates the discriminator on a batch of real and generated images, the next updates the generator through a frozen discriminator using labels that say "real". In Keras this usually needs a custom train_step or a GradientTape loop.

Common problems: mode collapse (the generator produces only a few kinds of outputs), unstable training and difficulty judging quality. Tricks include DCGAN design guidelines (strided convolutions, batch normalization, LeakyReLU in the discriminator), label smoothing and the Wasserstein loss (WGAN). Image quality is often measured with the Fréchet Inception Distance (FID) – lower is better.

## Diffusion models
Diffusion models gradually add noise to data and learn to reverse the process step by step. They have largely replaced GANs for high-quality image generation (e.g. Stable Diffusion) because training is more stable.

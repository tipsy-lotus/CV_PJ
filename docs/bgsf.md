# Direction B: Boundary-Guided Skip Fusion (BGSF)

B is ResNet34 U-Net + the pre-existing training-only auxiliary boundary head and boundary loss (weight 0.1). B+BGSF changes only the optional skip gate. The loss and supervision are unchanged.

The cue is the sum of absolute spatial differences of the channel-mean activation from the shallowest encoder feature, assigned to both sides of each difference. Its bounded normalization is edge / (edge + spatial mean(edge) + 1e-6). The detached, label-free cue is area-resized to each of the four skip resolutions, then used to multiply each skip by 1 + 0.5*tanh(gain)*cue. Each skip has one learned gain per channel (512 gains in total across skips), initialized to zero, so trainable model parameters shared with B start from identical initialization. Raw input and the bottleneck are unchanged. The gate is active at inference and uses neither labels nor the final decoder boundary head.

Use configs/ablations/B_BGSF.yaml and retain the original B training data and evaluation protocol: 24,080/6,020, size 512, batch 8, seed 42, 40 epochs, 2-pixel boundary radius, select by validation mean Dice. The VS Code task is CV Final: Train B plus BGSF. Its terminal is the actual trainer; the separate console file is a read-only mirror for monitoring. Original B outputs remain in outputs/unet_B; new outputs are in outputs/unet_B_BGSF.

On this Windows host the task sets OMP_NUM_THREADS=2 and MKL_NUM_THREADS=2 after a first-batch allocation error. DataLoader workers (4), model, batch and all experiment settings remain unchanged.

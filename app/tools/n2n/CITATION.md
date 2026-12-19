# DSND Filter (Deep Sky Neural Denoiser): what it is built on

The DSND Filter is our own network. Its weights come only from our own Seestar subs: 3,542 subs of 20 targets, with 16 targets used for training and 4 held out. It is built from published methods, credited here.

## Training method: Noise2Noise

> Lehtinen, J., Munkberg, J., Hasselgren, J., Laine, S., Karras, T., Aittala, M., & Aila, T. (2018).
> **Noise2Noise: Learning Image Restoration without Clean Data.**
> *Proceedings of the 35th International Conference on Machine Learning (ICML 2018)*, PMLR 80, 2965–2974.
> arXiv:1803.04189

Their result is that a network trained with an L2 loss to map one noisy image to another, independently noisy image of the same scene converges to the clean expectation. No clean target is ever needed.

How we use it:
- Each training pair is two half-stacks of the same target from different subs, registered on the same pinned frame (`make_pairs.py`, `dataset.py`); `train.py` holds the loss.
- Their premise is that the two noise realisations are independent. That is why the pinned frame is integrated in neither half, and why early/late halves are used (`make_pairs.py --split time`): noise shared by both halves would be learned as signal.

## Network: U-Net

> Ronneberger, O., Fischer, P., & Brox, T. (2015).
> **U-Net: Convolutional Networks for Biomedical Image Segmentation.**
> *Medical Image Computing and Computer-Assisted Intervention (MICCAI 2015)*, LNCS 9351, 234–241.
> arXiv:1505.04597

How we use it (`model.py`):
- 5-level encoder/decoder with skip connections, 96-768 channels.
- GroupNorm, SiLU, bilinear upsampling.
- Receptive field 245 px.

## Residual output: residual learning for denoising

> Zhang, K., Zuo, W., Chen, Y., Meng, D., & Zhang, L. (2017).
> **Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising.**
> *IEEE Transactions on Image Processing*, 26(7), 3142–3155.
> arXiv:1608.03981

How we use it (`model.py`): the network predicts a correction, so output = input + net(input). Its last layer is zero-initialised, so training starts from the identity.

## Ours

These parts are not from the papers above:
- the pair construction from our stacks (pin registration-only, early/late split);
- the pair check (alignment, gain, residual structure, shared noise);
- the 32-px agreement mask;
- the sky-only blend (`sky_blend.py`);
- the trained weights.

```bibtex
@inproceedings{lehtinen2018noise2noise,
  title     = {Noise2Noise: Learning Image Restoration without Clean Data},
  author    = {Lehtinen, Jaakko and Munkberg, Jacob and Hasselgren, Jon and Laine, Samuli and
               Karras, Tero and Aittala, Miika and Aila, Timo},
  booktitle = {Proceedings of the 35th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {80},
  pages     = {2965--2974},
  year      = {2018}
}
@inproceedings{ronneberger2015unet,
  title     = {U-Net: Convolutional Networks for Biomedical Image Segmentation},
  author    = {Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas},
  booktitle = {Medical Image Computing and Computer-Assisted Intervention -- MICCAI 2015},
  series    = {Lecture Notes in Computer Science},
  volume    = {9351},
  pages     = {234--241},
  year      = {2015}
}
@article{zhang2017dncnn,
  title   = {Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising},
  author  = {Zhang, Kai and Zuo, Wangmeng and Chen, Yunjin and Meng, Deyu and Zhang, Lei},
  journal = {IEEE Transactions on Image Processing},
  volume  = {26},
  number  = {7},
  pages   = {3142--3155},
  year    = {2017}
}
```

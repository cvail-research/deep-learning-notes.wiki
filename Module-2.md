# 2D Convolution
[Convolution](https://en.wikipedia.org/wiki/Convolution) is a simple mathematical operation that is fundamental to many common image processing operators [[1](https://medium.com/analytics-vidhya/image-convolution-from-scratch-d99bf639c32a)]. The idea behind convolution is to study how one function when mapped with another function brings out a new modified function. But that's a lot of words for what it really is in practice (when working with images).

We can think of an image as a 2Dimensional matrix containing pixel color values in the range of 0 to 255. 

<p align="center">
  <img src="https://github.com/user-attachments/assets/5b9a4b61-9063-4965-a4d3-34031aad0746" alt="image as matrix" style="max-width: 100%; height: auto;">
</p>

Now, realize that this matrix is the first function of our equation. Consequently, we need the second function that will map our first function (our image). This second function is known as kernels. In image processing; kernel, filter, convolution matrix, or mask is a small matrix used for blurring, sharpening, embossing, edge detection, and more [[1](https://medium.com/analytics-vidhya/image-convolution-from-scratch-d99bf639c32a), [2](https://docs.gimp.org/2.8/en/plug-in-convmatrix.html), [3](https://en.wikipedia.org//wiki/Kernel_(image_processing))].

<p align="center">
  <img src="https://github.com/user-attachments/assets/0751d46a-8983-4cbb-9d0e-5cb7f00571dd" alt="famous kernels" style="max-width: 100%; height: auto;">
</p>

Design of kernels is based on high levels mathematics. There, now that we have our two functions, you may wonder how they operate so that one maps to the other and we get the new function (a blurred image, with the edges highlighted, sharpened, etc.), well instead of trying to explain it, see for yourself: 

<p align="center">
  <img src="https://github.com/user-attachments/assets/2f424b57-c7b9-408c-947a-ef17cf75cec8" alt="2D_Convolution_Animation" style="max-width: 100%; height: auto;">
</p>

Simple, at the beginning the origin of the kernel will coincide with the corner of our image (in this case), a pointwise multiplication is computed, then all the values of this multiplication are added and the result will be the corner of the new image. Then the kernel origin will iterate through the whole image and we get our new image smoothed or sharpened, etc.

## Padding

As you could see in the animation above, when the kernel is at the edges of the image, it had values that did not match any in the image and these were multiplied by some numbers. Those numbers that 'extend' the image are called **padding**. Padding involves adding extra pixels around the border of the image before convolution [[4](https://www.geeksforgeeks.org/cnn-introduction-to-padding/)]. 

There are several types of paddings used in deep learning:
- **Valid**: This type of padding can be considered as no padding. Here the output image is smaller than the input image.

<p align="center">
  <img src="https://github.com/vdumoulin/conv_arithmetic/blob/master/gif/no_padding_no_strides.gif" alt="valid_padding_animation" height='400'>
</p>

- **Same**: Here, padding is added to the input image such that the size of the output image is the same as the input image (this is the type of padding that has the first convolution animation we saw).

<p align="center">
  <img src="https://github.com/vdumoulin/conv_arithmetic/blob/master/gif/same_padding_no_strides.gif" alt="same_padding_animation" height='400'>
</p>

- **Full**: Unlike the previous two types that reduce or maintain the image size, this one increases it. This can be achieved with a suitable padding.

<p align="center">
  <img src="https://github.com/vdumoulin/conv_arithmetic/blob/master/gif/full_padding_no_strides.gif?raw=true" alt="same_padding_animation" height='400'>
</p>

If you want to study a little bit in depth why padding is used, I recommend you to check the following resources [[5](https://d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html), [6](https://analyticsindiamag.com/developers-corner/guide-to-different-padding-methods-for-cnn-models/), [7](https://arxiv.org/pdf/1603.07285)]. Additionally, you can also vary the values with which the padding is filled, some of these variations are: with zeros, with a constant, with a reflection or with a replication, see it in detail [here](https://github.com/christianversloot/machine-learning-articles/blob/main/using-constant-padding-reflection-padding-and-replication-padding-with-keras.md).

![filling padding](https://github.com/user-attachments/assets/f9d068bf-5869-4c53-9a04-f7994c26b62a)

## Kernel Size

Basically, the number of columns and rows that our filter/kernel will have. The following are the most commonly used sizes.

![kernel size](https://github.com/user-attachments/assets/27044558-ac52-491b-b54f-a6d466046bcf)


## Stride


## Let's combine them

<p align="center">
  <img src="https://github.com/user-attachments/assets/464113ed-971f-4845-8b05-b3ed90052554" alt="image with parameters" height='400'>
</p>

# Convolutions in Neural Networks

- https://animatedai.github.io/

# Encoder

- https://bouzouitina-hamdi.medium.com/alexnet-imagenet-classification-with-deep-convolutional-neural-networks-d0210289746b
- https://github.com/dansuh17/alexnet-pytorch
- https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf
- https://blog.paperspace.com/vgg-from-scratch-pytorch/
- https://arxiv.org/abs/1409.1556
- https://www.youtube.com/watch?v=gKCuWBpg1bU&list=PLWzLQn_hxe6YL-9JiKwIZqIuB8jliA-Fs&index=11
- https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=7780459

# Decoder

- https://pytorch.org/docs/stable/generated/torch.nn.Upsample.html
- https://towardsdatascience.com/what-is-transposed-convolutional-layer-40e5e6e31c11
- https://github.com/semilleroCV/deep-learning-notes/blob/main/notebooks/modules/pixel-shuffle.ipynb
- https://www.youtube.com/watch?v=FqRYbnKXjhE

# Autoencoder

- https://www.youtube.com/watch?v=IHq1t7NxS8k
- https://arxiv.org/abs/1505.04597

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

Simple, at the beginning the origin of the kernel will coincide with the corner of our image (in this case), an element-wise multiplication is computed, then all the values of this multiplication are added, and the result will be the corner of the new image. Then the kernel origin will iterate through the whole image and we get our new image smoothed or sharpened, etc.

## Padding

As you could see in the animation above, when the kernel is at the edges of the image, it had values that did not match any in the image and these were multiplied by some numbers. Those numbers that 'extend' the image are called **padding**. Padding involves adding extra pixels around the border of the image before convolution [[4](https://www.geeksforgeeks.org/cnn-introduction-to-padding/)]. 

There are several types of paddings used in deep learning (*blue maps are inputs, and cyan maps are outputs*) [[5](https://arxiv.org/pdf/1603.07285)]:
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

Additionally, you can also vary the values with which the padding is filled, some of these variations are: with zeros, with a constant, with a reflection, with a replication or circularly, see it in detail [here](https://github.com/christianversloot/machine-learning-articles/blob/main/using-constant-padding-reflection-padding-and-replication-padding-with-keras.md). Here you may also notice that the amount of padding that is added horizontally should not be strictly the same as vertically. There are cases where more is added in one direction than in the other.

![filling padding](https://github.com/user-attachments/assets/486b1de8-0f84-467d-8a7a-82a866b7c110)

If you want to study a little bit in depth **why padding is used**, I recommend you to check the following resources [[6](https://d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html), [7](https://analyticsindiamag.com/developers-corner/guide-to-different-padding-methods-for-cnn-models/)].

## Kernel Size

Basically, the height and width that our filter/kernel will have. The following are the most commonly used sizes.

<p align="center">
  <img src="https://github.com/user-attachments/assets/6387e170-846c-42ba-9ec8-64eb0f73e7dd" alt="kernel size" height='400'>
</p>

## Stride

The stride is a parameter of the convolution operation that refers to the number of pixels by which the filter matrix moves across the input matrix. When the stride is 1, the filter moves across the input matrix 1 pixel at a time. When the stride is 2, the filter jumps 2 pixels at a time as we slide it around. And so on [[8](https://medium.com/@nerdjock/convolutional-neural-network-lesson-5-strides-2ffdeacf8f2c)]. It looks like this:

<p align="center">
  <img src="https://github.com/user-attachments/assets/71dff523-97ed-4622-84b2-82553945cfb2" alt="horizontal_stride_andrew_ng" width="600">
  <img src="https://github.com/user-attachments/assets/ce7d7d0d-e207-4e67-94ef-4e92914ff9b5" alt="vertical_stride_andrew_ng" width="600">
</p>

As you may have noticed, the stride can be configured to be applied both vertically and horizontally. One note to mention is that the convolution is not computed if the kernel is NOT fully contained within the image.

<p align="center">
  <img src="https://github.com/user-attachments/assets/38ce2a2c-662c-4abf-8290-c11137c384ef" alt="stride_not_computed" height='400'>
</p>

## Let's combine them

<p align="center">
  <img src="https://github.com/user-attachments/assets/464113ed-971f-4845-8b05-b3ed90052554" alt="image with parameters" height='400'>
</p>

At the end you will have several parameters (there are more) that you can configure to your liking. For example, in [Pytorch](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) these parameters are called as follows. 

```python
torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)
```

- `kernel_size`: controls the filter size
- `stride`: controls the stride for the cross-correlation, a single number or a tuple.
- `padding`: controls the amount of padding applied to the input. It can be either a string {‘valid’, ‘same’} or an int / a tuple of ints giving the amount of implicit padding applied on both sides.
- `padding_mode`: controls with which method we are going to fill the padding

# Convolutions in Neural Networks

As you are curious you may have wondered what `in_channels`, `out_channels`, `dilation`, `groups`, `bias` mean (`device` and `dtype` are related to the hardware and data type with which the computation will be performed, so we will not deal with them). So, I would like to welcome you to true convolution, the one that allows us to classify puppies in images, tell us in which pixels a person is located, detect objects and even classify breast cancer ;).

<p align="center">
  <img src="https://github.com/animatedai/animatedai.github.io/blob/main/media/convolution-animation-3x3-kernel.gif" alt="true_convolution" height='400'>
</p>

I strongly recommend you to watch the explanations of the following [channel](https://www.youtube.com/@animatedai/videos), they are extremely valuable to understand these concepts. 

## In channels and Out channels

The **input channels** are the number of matrices that represent our image, for example, in a grayscale image only one matrix is needed (`in_channels = 1`), this is the case of the images that we were seeing in the [2D Convolution section](https://github.com/semilleroCV/deep-learning-notes/wiki/Module-2#2d-convolution). But in case of an RGB image we need three (`in_channels = 3`) or in case of a spectral image we need several.

<p align="center">
  <img src="https://github.com/user-attachments/assets/6872bd4f-72ec-4b69-b88d-6c820c8484df" alt="in_channels" height='400'>
</p>

And the **output channels** are the number of filters through which we will convolve our **input channels**. These filters will have the same depth as the input channels. For example, if we create our convolution with the following parameters:

```python
torch.nn.Conv2d(in_channels=3, out_channels=1, kernel_size=3, stride=1, padding='valid')
```

We will have one (1) filter of size 3x3 with three (3) depth channels that will convolve with our input image that also has three (3) depth channels, visually it will look like this:

<p align="center">
  <img src="https://github.com/user-attachments/assets/0477900a-ff35-4861-ba36-1bafcf8097c9" alt="pre_out_channels" height='400'>
</p>

In the gif, what you see shaded in the image is the filter iterating through each input channel. Then, each cube that appears is the result of the element-wise multiplication between each input channel and its corresponding filter channel. And at this moment you see that three (3) channels come out of the convolution, and we put that we wanted only one (`out_channels=1`), so, what happens now is to add those three channels to end up with only one.

<p align="center">
  <img src="https://github.com/user-attachments/assets/3b32fda3-89b4-474b-904f-e63e51d827a6" alt="out_channels" height='400'>
</p>

Thanks to the following [source](https://towardsdatascience.com/intuitively-understanding-convolutions-for-deep-learning-1f6f42faee1) for the images, I invite you to check it out.

## Bias

Finally, then there’s the bias term. The way the bias term works here is that each output filter has one bias term. The bias gets added to the output channel so far to produce the final output channel [[9](https://inderpreet221099.medium.com/the-convnet-world-f227931d5570)].

<p align="center">
  <img src="https://miro.medium.com/v2/resize:fit:588/format:webp/1*RYYucIh3U-YFxrIkyQKzRw.gif" alt="bias_term" height='400'>
</p>

An [example](https://inderpreet221099.medium.com/the-convnet-world-f227931d5570) both visually and mathematically of what is going on that I like is the following. In this example we have `in_channels = 3` (any RGB image), with a particular padding and we are convolving it with one (1) filter. 

<p align="center">
  <img src="https://miro.medium.com/v2/resize:fit:720/format:webp/1*Ch23Xi-vJt_hDSBGDAx5PA.gif" alt="complete_example" height='400'>
</p>

## Dilation

<p align="center">
  <img src="https://miro.medium.com/v2/resize:fit:640/format:webp/1*mlHFvK6H_wMCyURSZNZWGQ.png" alt="dilated_convolution" style="max-width: 100%; height: auto;">
</p>

The left one is the standard convolution. The right one is the dilated convolution. We can see that at the summation, it is s+lt=p that we will skip some points during convolution [[10](https://towardsdatascience.com/review-dilated-convolution-semantic-segmentation-9d5a5bd768f5)]. Don't worry, you don't have to be a math major to know what the equation does, visually it's very easy to understand:

<table style="width:100%; table-layout:fixed;" align="center">
  <tr>
    <td><img src="https://miro.medium.com/v2/resize:fit:640/format:webp/0*oX5IPr7TlVM2NpEU.gif" alt="dilated_l_1" width="400"></td>
    <td><img src="https://miro.medium.com/v2/resize:fit:640/format:webp/0*3cTXIemm0k3Sbask.gif" alt="dilated_l_2" width="400"></td>
  </tr>
  <tr>
    <td>Standard Convolution (l=1)</td>
    <td>Dilated Convolution (l=2)</td>
  </tr>
</table>

On the left we have the standard convolution l=1 and on the right we have an example of dilated convolution when l=2 (same as `torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, stride=1, padding=0, dilation=2)`). We can see that the receptive field is larger compared to the standard one. 

<p align="center">
  <img src="https://github.com/user-attachments/assets/4aba509d-6770-46eb-8bcc-b1215ac3ae62" alt="some_dilated_examples" height='400'>
</p>

The above figure shows more examples about the receptive field. What is this useful for? Well, according to [Yu and Koltun (2015)](https://arxiv.org/abs/1511.07122) dilated convolutions support exponentially expanding receptive fields without losing resolution or coverage. They developed a new convolutional network module (in 2015) based on dilated convolutions for semantic segmentation and increased the accuracy of state-of-the-art.

## Groups

The idea here is to 'separate' the number of channels that the filters will have in N groups (up to the maximum number of input channels). Honestly, I would try to explain textually how it works, but the following [video](https://www.youtube.com/watch?v=vVaRhZXovbw) does it better, so I'll just leave the gifs he uses to have them at hand.

<table style="width:100%; table-layout:fixed;" align="center">
  <tr>
    <td><img src="https://github.com/animatedai/animatedai.github.io/blob/main/media/convolution-animation-3x3-kernel.gif?raw=true" alt="groups_1" width="500"></td>
    <td><img src="https://github.com/animatedai/animatedai.github.io/blob/main/media/convolution-animation-3x3-kernel-2-groups.gif?raw=true" alt="groups_2" width="500"></td>
  </tr>
  <tr>
    <td>1 Group	</td>
    <td>2 Groups</td>
  </tr>
</table>

To contribute something (because the video is great), the two-group convolution in code would look like this:
```python
torch.nn.Conv2d(in_channels=8, out_channels=8, kernel_size=3, stride=1, padding=0, dilation=1, groups=2)
```

The main purpose of doing this is to reduce the computational complexity (in the [Encoder](https://github.com/semilleroCV/deep-learning-notes/wiki/Module-2#encoder) we will study why) of performing such deep operations.

### Depthwise Convolution

What we do here is to use as many groups as there are channels in the input. Again, thanks to [Animated AI](https://animatedai.github.io/) for making the following animation:

<p align="center">
  <img src="https://github.com/animatedai/animatedai.github.io/blob/main/media/depthwise-convolution-animation-3x3-kernel.gif?raw=true" alt="depthwise_convolution" height='400'>
</p>

```python
torch.nn.Conv2d(in_channels=8, out_channels=8, kernel_size=3, stride=1, padding=0, dilation=1, groups=8)
```

It is as if we had a grayscale image (a single channel) and convolved it with one (1) filter, that for eight times and at the end we concatenated everything. But if we do this repeatedly we will lose all the information that is related between the channels (at the depth level).

### Depthwise-Separable Convolution

**Pointwise Convolution**: To remedy the Depthwise Convolution problem and use as little computation as possible, one by one or pointwise convolutions are applied to map correlations at depth level. In code it looks like this (check the kernel_size and groups):

```python
torch.nn.Conv2d(in_channels=8, out_channels=8, kernel_size=1, stride=1, padding=0, dilation=1, groups=1)
```

If we apply the two types of convolution one after the other, it will look like this (i recommend you to watch the [video](https://youtu.be/vVaRhZXovbw?t=143) to understand it):

<p align="center">
  <img src="https://github.com/animatedai/animatedai.github.io/blob/main/media/depthwise-separable-convolution-animation-3x3-kernel.gif?raw=true" alt="depthwise_separable_convolution" height='400'>
</p>

Here is the code:

```python
torch.nn.Sequential(
  torch.nn.Conv2d(in_channels=8, out_channels=8, kernel_size=3, stride=1, padding=1, groups=8, bias=False), # depthwise
  torch.nn.Conv2d(in_channels=8, out_channels=8, kernel_size=1, stride=1, padding=0, groups=1, bias=False) # pointwise
)
```

The intuition behind this is that cross-channel correlations (at the depth level) and spatial correlations are sufficiently decoupled that it is preferable not to map them at the same time [[11](https://arxiv.org/abs/1610.02357)].

## Deformable

This type of convolution gained popularity in 'Deformable Convolutional Networks' a paper published by [Dai et al. (2017)](https://arxiv.org/abs/1703.06211). They assure that a key issue with traditional convolutions is their inability to adapt to geometric variations and transformations. Using fixed geometric structures [[12](https://medium.com/@alejandro.itoaramendia/deformable-convolutional-networks-a-complete-guide-eadd9f1f8ce2)].

One way to attack this problem is to perform transformations to the input images (data augmentation) but they explored something different, instead of transforming the inputs, why not transform the convolutions. So what are deformable convolutions? Deformable convolutions allows the filter to dynamically adjust its sampling locations with learnable offsets so that a better spatial relationship of the input data may be modelled.

<table style="width:100%; table-layout:fixed;" align="center">
  <tr>
    <td><img src="https://github.com/user-attachments/assets/06e1ac3e-4f21-45a6-b9fe-efe9d8d37fb0" alt="standard_convolution" width="400"></td>
    <td><img src="https://github.com/user-attachments/assets/5437c5d9-d5fc-4eb2-bf97-baa6e10f885a" alt="deformed_convolution_1" width="400"></td>
    <td><img src="https://github.com/user-attachments/assets/40353dca-a73c-493c-a388-d46d93bf6e3b" alt="deformed_convolution_2" width="400"></td>
    <td><img src="https://github.com/user-attachments/assets/09cf5c00-e1cf-45c0-9814-c05e1358c54a" alt="deformed_convolution_3" width="400"></td>
  </tr>
  <tr>
    <td width="25%">Regular sampling grid (green points) of standard convolution</td>
    <td width="25%">Deformed sampling locations (dark blue points) with augmented offsets (light blue arrows) in deformable convolution</td>
    <td width="25%">Special case of deformable convolution</td>
    <td width="25%">Special case of deformable convolution</td>
  </tr>
</table>

How does this work? First we have to go over standard convolution, so imagine the region that a filter looks at as a grid. To each pixel, we are going to put some coordinates (offset=0). Standard convolution multiplies each filter weight with its corresponding coordinate (offset=0) in the field we are looking at in the image.

<table style="width:100%; table-layout:fixed;" align="center">
  <tr>
    <td><img src="https://miro.medium.com/v2/resize:fit:720/format:webp/1*GODqmhOsnUkRiign4NIryg.png" alt="field_grid" width="500"></td>
    <td><img src="https://github.com/user-attachments/assets/fa29b8cc-8ba9-4b0f-9f9b-d16bae1146c0" alt="groups_2" width="500"></td>
  </tr>
  <tr>
    <td>Field of the image that the filter is looking at as a grid</td>
    <td>Standard convolution modeled in a different way</td>
  </tr>
</table>

In deformable convolutions, we introduce a grid R that is augmented by offsets $\Delta p_{n}$. This essentially means that the grid R becomes irregular and grid boxes shift ever so slightly. Understand that what is shifted is not the filter, it is the fields that the filter looks at, specifically, the pixel value by which the filter weights are multiplied.

<p align="center">
  <img src="https://miro.medium.com/v2/resize:fit:1400/format:webp/1*l3zG29qGdwOmCB8ylU6yeA.png" alt="deformable_grid" height='400'>
</p>

The numerical value of a pixel results from the combination (by means of bilinear interpolation) of several nearby pixels, depending on the offset applied to it. Let's see how:

<p align="center">
  <img src="https://miro.medium.com/v2/resize:fit:2000/format:webp/1*dTpnDmDoczUqgqZMnGUgUQ.png" alt="value_of_offset_pixel" height='400'>
</p>

Brief explanation about the example (stolen from [here](https://medium.com/@alejandro.itoaramendia/deformable-convolutional-networks-a-complete-guide-eadd9f1f8ce2)):
- In the image above, there are four pixels with their values shown.
- In green, an offset pixel **p** with a fractional location is shown. Note that **p's** original pixel location is **not important** as bilinear interpolation depends only on surrounding pixels.
- We must use the **same reference point** for each pixel when measuring the **offset distance** between pixels. In this example, I chose the top left-hand corner of each pixel (other points such as top right, bottom left or centre, could have also been chosen).
- $\mathbf{G(q, p) = 0}$ for all pixels not in the offset pixel’s immediate surrounding. This is because $\mathbf{g(a, b) = max(0, 1 - |a - b|) = 0 as 1 - |a - b| < 0}$ for all pixels **q** further that one pixel length from the offset pixel **p**. This is why we **only use four pixels** for bilinear interpolation.
- Substituting all the values gives us an approximate pixel value of 5, which makes sense if we look at it visually.

The visual implementation looks like this:

<p align="center">
  <img src="https://github.com/user-attachments/assets/f73eaa83-efc6-4632-8e97-81929ef06e02" alt="deformable_conv_pipeline" height='400'>
</p>

How is this implemented in code? Don't worry (fortunately) they already did, if you want to experiment with this type of convolution you can find its implementation in [Pytorch](https://pytorch.org/vision/main/generated/torchvision.ops.deform_conv2d.html):

```python
torchvision.ops.deform_conv2d(input: Tensor, offset: Tensor, weight: Tensor, bias: Optional[Tensor] = None, stride: Tuple[int, int] = (1, 1), padding: Tuple[int, int] = (0, 0), dilation: Tuple[int, int] = (1, 1), mask: Optional[Tensor] = None)
```

# Pooling

All that this layer does is reduce the amount of computing power needed to process the data. This is accomplished by further reducing the size of the featured matrix. In this layer, we are attempting to isolate the most important properties of a small neighborhood [[13](https://medium.com/@Suraj_Yadav/in-depth-knowledge-of-convolutional-neural-networks-b4bfff8145ab)].

There are two types of widely used pooling in CNN layer:

- **Max Pooling**: is merely a rule that takes the maximum of a region, and it is useful for moving forward with the most significant aspects of a picture. The max pooling algorithm chooses the pixels in an image that are the brightest. It comes in handy in situations in which the background of the image is dark and we are only interested in the pixels that are bright in the image.

- **Average Pooling**: Unlike Max Pooling, which removes all non-essential parts from a block or pool, Average Pooling keeps significant information about the “less important” aspects. However, unlike Maximizing your pooling, Average Pooling doesn’t simply discard them. Any situation in which this kind of information might be helpful could benefit from knowing this information.

<table style="width:100%; table-layout:fixed;" align="center">
  <tr>
    <td><img src="https://miro.medium.com/v2/resize:fit:720/format:webp/1*fXxDBsJ96FKEtMOa9vNgjA.gif" alt="max_and_avg_pool" height="400"></td>
    <td><img src="https://miro.medium.com/v2/resize:fit:720/format:webp/1*ypIfJX7iWX6h6Kbkfq85Kg.png" alt="max_vs_avg_pool" height="400"></td>
  </tr>
  <tr>
    <td>Visual example of both types</td>
    <td>Comparison of how they affect</td>
  </tr>
</table>

Images are taken from [here](https://pub.towardsai.net/introduction-to-pooling-layers-in-cnn-dafe61eabe34). Both are also implemented in Pytorch ([max](https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html), [average](https://pytorch.org/docs/stable/generated/torch.nn.AvgPool2d.html))! Those in the GIF on the left are implemented as follows:

```python
torch.nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, return_indices=False, ceil_mode=False)
torch.nn.AvgPool2d(kernel_size=2, stride=2, padding=0, dilation=1, return_indices=False, ceil_mode=False)
```

## Global Pooling Layers:

Global Pooling Layers often replace the classifier’s fully connected or Flatten layer. The model instead ends with a convolutional layer that produces as many feature maps as there are target classes and performs global average pooling on each of the feature maps to combine each feature map into a single value [[14](https://pub.towardsai.net/introduction-to-pooling-layers-in-cnn-dafe61eabe34)].

<p align="center">
  <img src="https://www.googleapis.com/download/storage/v1/b/kaggle-forum-message-attachments/o/inbox%2F2380649%2F92fb3e20327f430f25e844b4f6855d75%2Fglobal_average_pooling.png?generation=1597863103042113&alt=media" alt="global_average_pooling" height='400'>
</p>

In the image, 'd' is equal to the number of channels. The word 'GAP' in the image refers to **G**lobal **A**verage **P**ooling, although it can also be implemented with Max, i.e. 'GMP'. As usual, they are also implemented in Pytorch! ([GAP](https://pytorch.org/docs/master/generated/torch.nn.AdaptiveAvgPool2d.html#torch.nn.AdaptiveAvgPool2d), [GMP](https://pytorch.org/docs/master/generated/torch.nn.AdaptiveMaxPool2d.html#torch.nn.AdaptiveMaxPool2d)).

# Encoder

## Play with a demo

First I would like you to start playing with the following [simulator](https://poloclub.github.io/cnn-explainer/), it is quite good and maybe it will help you to better understand the concepts that we reviewed in the previous sections, if you do not understand it at first you can see the following [tutorial](https://www.youtube.com/watch?v=HnWIHWFbuUQ) that is at the end of its page.

## History

Let's start with a bit of history. The first widely recognized convolutional neural network (CNN) that (to my knowledge) was designed is [LeNet](https://www.researchgate.net/publication/2985446_Gradient-Based_Learning_Applied_to_Document_Recognition), created by Yann LeCun in the late 1980s. It was one of the earliest neural networks to use **convolution** and **pooling** layers, paving the way for modern deep learning applications in image recognition. 

<p align="center">
  <img src="https://camo.githubusercontent.com/f997f4eaf9d856b1b90de519e1920cf3cb05f5a3bbc6b1d830e80524fb526af6/68747470733a2f2f63646e2d696d616765732d312e6d656469756d2e636f6d2f6d61782f313230302f312a315449316147425a3464796252365f5f444939647a412e706e67" alt="lenet_5" height='400'>
</p>

I am sure that after having reviewed the initial concepts, you are not so lost when looking at the architecture. Maybe you are wondering what are the **feature maps**. **Feature map** and **activation map** mean exactly the same thing. It is called an activation map because it is a mapping that corresponds to the activation of different parts of the image, and also a feature map because it is also a mapping of where a certain kind of feature is found in the image [[15](https://stats.stackexchange.com/questions/291820/what-is-the-definition-of-a-feature-map-aka-activation-map-in-a-convolutio)].

If we look again at the animation that I like so much of the convolution, exactly the **feature maps** are that three-dimensional aquamarine cube through which the filters will be convolved. The same way, the rainbow cube that comes out after applying the convolutions is a **feature map**.

<p align="center">
  <img src="https://github.com/animatedai/animatedai.github.io/blob/main/media/convolution-animation-3x3-kernel.gif" alt="true_convolution" height='400'>
</p>

As you can see from the LeNet architecture and the convolution animation, as convolutions are made, the dimension of the features (i.e. the number of channels) increases while the height and width of the features decreases. In other words, what is happening there is that the image information is being **encoded**. 

LeNet's main limitations were due to computational power, as it relied on CPUs for training. This restricted its ability to process larger datasets or complex images efficiently. But LeCun did not give up and in 2012 designed an architecture quite similar to LeNet, but with the difference that its computations were computed on 2 GPUs (yes!, parallelization). This architecture is called [AlexNet](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) and was a breakthrough that used convolutional nets to almost halve the error rate for object recognition, and precipitated the rapid adoption of deep learning by the computer vision community [[16](https://hal.science/hal-04206682/document)].

<p align="center">
  <img src="https://iq.opengenus.org/content/images/2019/01/alexnet1.jpg" alt="alexnet" height='300'>
</p>

You may think that the image was cropped, but no, this is how it was originally included in the paper.

## We need to going deeper

The features found in deeper layers of a CNN are high level features because they have a lot of information at the image depth level, but very low information at the spatial level, while the features found in initial layers are low level features because they have very low information at the depth level, but are quite rich with spatial information.

- https://bouzouitina-hamdi.medium.com/alexnet-imagenet-classification-with-deep-convolutional-neural-networks-d0210289746b (alexnet)
- https://github.com/dansuh17/alexnet-pytorch (alexnet)
- https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf (alexnet)
- https://blog.paperspace.com/vgg-from-scratch-pytorch/ (vgg)
- https://arxiv.org/abs/1409.1556 (vgg)
- https://www.youtube.com/watch?v=C86ZXvgpejM (inception) -> reduced computational cost
- https://www.youtube.com/watch?v=gKCuWBpg1bU&list=PLWzLQn_hxe6YL-9JiKwIZqIuB8jliA-Fs&index=11 (resnet) -> vanishing gradient
- https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=7780459 (resnet)
- https://towardsdatascience.com/review-xception-with-depthwise-separable-convolution-better-than-inception-v3-image-dc967dd42568 (xception)

# Decoder

## Upsample

- https://pytorch.org/docs/stable/generated/torch.nn.Upsample.html
## ConvTranspose2d

- https://towardsdatascience.com/what-is-transposed-convolutional-layer-40e5e6e31c11

## Pixel Shuffle

- https://github.com/semilleroCV/deep-learning-notes/blob/main/notebooks/modules/pixel-shuffle.ipynb
- https://www.youtube.com/watch?v=FqRYbnKXjhE

# Autoencoder

- https://www.analyticsvidhya.com/blog/2021/06/autoencoders-a-gentle-introduction/ (i like the image)
- https://en.wikipedia.org/wiki/Autoencoder (i like the image too)
- https://www.youtube.com/watch?v=IHq1t7NxS8k
- https://arxiv.org/abs/1505.04597

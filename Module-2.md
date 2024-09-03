# 2D Convolution
[Convolution](https://en.wikipedia.org/wiki/Convolution) is a simple mathematical operation that is fundamental to many common image processing operators [[1](https://medium.com/analytics-vidhya/image-convolution-from-scratch-d99bf639c32a)]. The idea behind convolution is to study how one function when mapped with another function brings out a new modified function. But that's a lot of words for what it really is in practice (when working with images).

We can think of an image as a 2Dimensional matrix containing pixel color values in the range of 0 to 255. 

![image as matrix](https://github.com/user-attachments/assets/5b9a4b61-9063-4965-a4d3-34031aad0746)

Now, realize that this matrix is the first function of our equation. Consequently, we need the second function that will map our first function (our image). This second function is known as kernels. In image processing; kernel, filter, convolution matrix, or mask is a small matrix used for blurring, sharpening, embossing, edge detection, and more [[1](https://medium.com/analytics-vidhya/image-convolution-from-scratch-d99bf639c32a), [2](https://docs.gimp.org/2.8/en/plug-in-convmatrix.html), [3](https://en.wikipedia.org//wiki/Kernel_(image_processing))].

![famous kernels](https://github.com/user-attachments/assets/0751d46a-8983-4cbb-9d0e-5cb7f00571dd)

Design of kernels is based on high levels mathematics. There, now that we have our two functions, you may wonder how they operate so that one maps to the other and we get the new function (a blurred image, with the edges highlighted, sharpened, etc.), well instead of trying to explain it, see for yourself: 

![2D_Convolution_Animation](https://github.com/user-attachments/assets/2f424b57-c7b9-408c-947a-ef17cf75cec8)

Simple, at the beginning the origin of the kernel will coincide with the corner of our image, a pointwise multiplication is computed, then all the values of this multiplication are added and the result will be the corner of the new image. Then the kernel origin will iterate through the whole image and we get our new image smoothed or sharpened, etc.

## Padding

As you could see in the animation above, when the kernel is at the edges of the image, it had values that did not match any in the image and these were multiplied by some numbers. Those numbers that 'extend' the image are called **padding**. Padding involves adding extra pixels around the border of the image before convolution [[4](https://www.geeksforgeeks.org/cnn-introduction-to-padding/)]. 



## Let's combine them

![image with parameters](https://github.com/user-attachments/assets/464113ed-971f-4845-8b05-b3ed90052554)



# Convolutions
# Encoder
# Decoder
# Autoencoder

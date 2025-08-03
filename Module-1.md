Neuron and Neural Networks
Weight initialization
Activation functions
Loss functions
Backpropagation
Dataloaders
Metrics
Overfitting and underfitting

# 1.1 Introduction to Deep Learning

## What is Deep Learning? 

Artificial Intelligence (AI), Machine Learning (ML), and Deep Learning (DL) are foundational concepts in modern computer science. Although often confused, they are not the same. They are distinct concepts that form a clear hierarchy: Machine Learning is a subfield of AI, and Deep Learning is a specialized branch of Machine Learning.

Machine learning includes straightforward methods such as linear regression and decision trees as well as more sophisticated techniques like random forests and support vector machines. These approaches are generally easier to interpret than deep learning. Deep learning uses artificial neural networks with many layers to model complex patterns. These networks, inspired by the human brain’s structure, excel at learning from large volumes of data.

## Its importance

Deep learning has become a cornerstone of modern artificial intelligence because it can automatically discover intricate patterns in data without manual feature engineering. By stacking many layers of artificial neurons, deep learning models learn hierarchical representations, ranging from simple edges in images to abstract concepts such as faces or objects, and enable breakthroughs in computer vision, natural language processing, and beyond.

Deep learning scales effortlessly on large datasets and takes full advantage of modern hardware such as GPUs and TPUs. It transforms raw inputs like images, text and audio into meaningful insights that power real-time speech recognition and machine translation with near-human accuracy. In healthcare, it enables medical image analysis that can detect diseases earlier than radiologists, and in transportation, it drives autonomous vehicles capable of navigating complex environments. Wherever data is abundant and patterns are subtle, deep learning unlocks innovation, pushes performance boundaries and opens possibilities that were unimaginable just a decade ago.

## Applications

* **Computer Vision**

  * **Object Detection**: Amazon uses object detection in its fulfillment centers to scan shelves and identify products in real time, speeding up order picking and reducing stock-out errors.
  * **Image Classification**: Google Photos applies image classification to automatically tag and organize users’ photos by detecting people, places and objects.
  * **Semantic Segmentation**: Tesla’s Autopilot segments road scenes into drivable lanes, sidewalks and obstacles, enabling more precise path planning for autonomous driving.
  * **Medical Imaging Analysis**: DeepMind’s retinal screening system classifies eye scans to detect signs of diabetic retinopathy earlier and more reliably than standard clinical assessment.

* **Natural Language Processing (NLP)**

  * **Machine Translation**: DeepL and Google Translate use transformer-based models to translate text between dozens of languages with near-human fluency.
  * **Text Summarization**: OpenAI’s GPT-based APIs summarize long articles into concise abstracts, helping researchers and professionals digest information quickly.
  * **Sentiment Analysis**: Twitter employs sentiment analysis to monitor public opinion by classifying tweets as positive, negative or neutral in real time.
  * **Question Answering**: IBM Watson’s NLP models power customer-service chatbots that interpret user queries and retrieve exact answers from large knowledge bases.

* **Speech**

  * **Automatic Speech Recognition (ASR)**: Apple’s Siri and Amazon Alexa convert spoken commands into text with high accuracy, enabling hands-free device control and information retrieval.
  * **Text-to-Speech (TTS)**: Google’s WaveNet generates natural, human-like speech from text for use in virtual assistants, audiobooks and accessibility tools.
  * **Speaker Identification**: Banking apps use speaker identification to verify a caller’s identity by matching voice prints against enrolled profiles, strengthening security.
  * **Voice Translation**: Skype Translator leverages speech-to-text, machine translation and text-to-speech in sequence to provide near-instantaneous bilingual conversations.


# 1.2 Deep Learning Paradigms

## Supervised Learning Algorithms 

Supervised learning algorithms rely on a dataset where each example is *paired* with a label that indicates its target value. For instance, the MNIST dataset consists of 70,000 images of handwritten digits ranging from 0 to 9. Each image in MNIST is associated with one of 10 labels, representing the corresponding digit, which represent the corresponding digit. This label provides guidance for the algorithm, allowing it to correctly classify new examples based on the patterns it has learned.

## Unsupervised Learning Algorithms

Unsupervised learning algorithms use a dataset that *doesn't include* labels for the examples. The goal is to identify hidden patterns or structures in the data without predefined categories. For instance, in clustering tasks, an algorithm might analyze a set of images and group them based on similarities, without prior knowledge of what the images represent. Unlike supervised learning, there are no predefined labels to guide the model's learning process.

## Reinforcement Learning

Reinforcement Learning is a type of machine learning where an algorithm learns to make decisions by interacting with its environment and receiving feedback through rewards or penalties. The main idea is to learn from trial and error to achieve the best results over time. For example, in a computer vision task like a robot learning to navigate a room, the robot tries different actions and receives feedback. Positive feedback (rewards) is given when the robot avoids obstacles, while negative feedback (penalties) is given for collisions. The robot uses this feedback to improve its actions and learn the best way to move through the room.

Unlike supervised learning, which uses labeled data, or unsupervised learning, which finds patterns without labels, reinforcement learning relies on this feedback to learn and adjust its behavior. The system aims to find the best strategy, or policy, that maximizes the total reward over time.

# 1.3 Foundation of Neural Networks

## Rosenblatt's Perceptron

The perceptron is a simplified model of a biological neuron. In a biological neuron, there is a cell body, dendrites, and an axon. Connections between neurons, known as synapses, allow for communication. When a neuron receives enough stimuli through its dendrites, it becomes excited and sends a signal through its axon. This signal then travels to other neurons connected via synapses. Synaptic signals can be excitatory or inhibitory.

<p align="center">
  <img src="https://askabiologist.asu.edu/sites/default/files/resources/articles/neuron_anatomy.jpg" alt="biological neuron" style="max-width: 100%; height: auto;">
</p>

### Core components of Roseblatt's perceptron:

* **Inputs and Weights:** Each input is associated with a weight that determines its contribution to the perceptron’s output. These weights are parameters that the perceptron adjusts during the learning process.

* **Activation function:** The weighted sum of inputs is processed by an activation function, which introduces non-linearity into the network. This non-linearity is essential for neural networks to capture complex relationships between inputs and outputs, enabling them to learn complex patterns.

* **Learning Algorithm:** The perceptron learns by updating its weights according to the error between the predicted label and the ground-truth label. Rosenblatt's perceptron introduced the perceptron learning rule to guide this learning process.

<p align="center">
  <img src="https://sunlab.org/teaching/cse6250/spring2024/assets/img/perceptron.9d145786.jpg" alt="perceptron" style="max-width: 100%; height: auto;">
</p>

## 1.2.2 Multilayer Perceptrons

Multilayer Perceptrons (MLPs), also known as feedforward neural networks, are the simplest form of deep learning models. Their primary goal is to approximate a function $f^{* }$ that maps an input $x$ to a target label $y$. For example, in supervised classification, this can be expressed as $y=f^{* }(x)$. A feedforward neural network defines a mapping $y=f^{*}(x,\theta)$ and learns the value of the network parameters $\theta$ that result in the best function approximation.

Feedforward neural networks can be thought of as a combination of multiple different functions, each of these functions represent what are know as a layer. This lets us describe a neural network in the following form:

$$
f\left(x \right)=f^{\left(3\right)} \left( f^{\left(2\right)} \left( f^{\left(1\right)} \left(x\right) \right) \right)
$$

Where $f^{\left(1\right)}$ is the first layer, $f^{\left(2\right)}$ is the second layer, and so on. The depth of the model is determined by the number of functions that make up the network. The first layer is known as the input layer, while the final layer is referred to as the output layer. During the training phase, we want $f(x)$ to match $f^{* }(x)$.

<p align="center">
  <img src="https://media.licdn.com/dms/image/D5612AQGNjUevxbUE_A/article-cover_image-shrink_720_1280/0/1677211887007?e=2147483647&v=beta&t=cwgMLvP3kROyG-XNVzrNO6mBV52uHeNYLKFjPDcuhUI" alt="feedforward network" style="max-width: 100%; height: auto;">
</p>

# 1.3 Weight Initialization

Weight initialization is a crucial aspect of training neural networks, significantly impacting the learning process. Proper initialization of weights helps mitigate common issues like vanishing and exploding gradients, which can hinder the training of deep networks.

**Vanishing Gradients:** In deep networks, gradients are used to update the weights during backpropagation. When gradients become too small as they are propagated backward through the layers, it results in minimal weight updates. This problem, known as vanishing gradients, causes the network to learn very slowly or even prevent learning from progressing entirely. This typically occurs in networks with activation functions that squash their input into a small range, such as the sigmoid or hyperbolic tangent (tanh) functions. These functions are prone to the saturation problem, where gradients become nearly zero for large or small input values.


**Exploding Gradients:** Conversely, exploding gradients occur when gradients become excessively large during backpropagation. This can lead to unstable updates and cause the network weights to diverge, making training ineffective. Exploding gradients are often observed in deep networks or in networks with large initial weights.

To address these issues, weight initialization strategies are designed to ensure that gradients neither vanish nor explode. Some common approaches include:

* [Xavier (Glorot) Initialization](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf): This method initializes weights by drawing from a distribution with zero mean and variance inversely proportional to the number of input and output units. It is particularly effective for activation functions like sigmoid and tanh, as it helps maintain the variance of activations and gradients across layers.

* [He Initialization](https://arxiv.org/pdf/1502.01852v1): Specifically designed for ReLU (Rectified Linear Unit) activation functions, He initialization draws weights from a distribution with variance proportional to the number of input units. This approach helps mitigate the issue of vanishing gradients in networks using ReLU activations.

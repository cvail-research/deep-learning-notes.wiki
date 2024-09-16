Neuron and Neural Networks
Weight initialization
Activation functions
Loss functions
Backpropagation
Dataloaders
Metrics
Overfitting and underfitting

# 1.1 Deep Learning Paradigms

## 1.1.1 Supervised Learning Algorithms 

Supervised learning algorithms rely on a dataset where each example is *paired* with a label that indicates its target value. For instance, the MNIST dataset consists of 70,000 images of handwritten digits ranging from 0 to 9. Each image in MNIST is associated with one of 10 labels, representing the corresponding digit, which represent the corresponding digit. This label provides guidance for the algorithm, allowing it to correctly classify new examples based on the patterns it has learned.

## 1.1.2 Unsupervised Learning Algorithms

Unsupervised learning algorithms use a dataset that *doesn't include* labels for the examples. The goal is to identify hidden patterns or structures in the data without predefined categories. For instance, in clustering tasks, an algorithm might analyze a set of images and group them based on similarities, without prior knowledge of what the images represent. Unlike supervised learning, there are no predefined labels to guide the model's learning process.

## 1.1.3 Reinforcement Learning

Reinforcement Learning is a type of machine learning where an algorithm learns to make decisions by interacting with its environment and receiving feedback through rewards or penalties. The main idea is to learn from trial and error to achieve the best results over time. For example, in a computer vision task like a robot learning to navigate a room, the robot tries different actions and receives feedback. Positive feedback (rewards) is given when the robot avoids obstacles, while negative feedback (penalties) is given for collisions. The robot uses this feedback to improve its actions and learn the best way to move through the room.

Unlike supervised learning, which uses labeled data, or unsupervised learning, which finds patterns without labels, reinforcement learning relies on this feedback to learn and adjust its behavior. The system aims to find the best strategy, or policy, that maximizes the total reward over time.

# 1.2 Deep Neural Networks

## 1.2.1 Rosenblatt's Perceptron

The perceptron is a simplified model of a biological neuron. In a biological neuron, there is a cell body, dendrites, and an axon. Connections between neurons, known as synapses, allow for communication. When a neuron receives enough stimuli through its dendrites, it becomes excited and sends a signal through its axon. This signal then travels to other neurons connected via synapses. Synaptic signals can be excitatory or inhibitory.

<p align="center">
  <img src="https://askabiologist.asu.edu/sites/default/files/resources/articles/neuron_anatomy.jpg" alt="image as matrix" style="max-width: 100%; height: auto;">
</p>

### Core components of Roseblatt's perceptron:

* **Inputs and Weights:** Each input is associated with a weight that determines its contribution to the perceptron’s output. These weights are parameters that the perceptron adjusts during the learning process.

* **Activation function:** The weighted sum of inputs is processed by an activation function, which introduces non-linearity into the network. This non-linearity is essential for neural networks to capture complex relationships between inputs and outputs, enabling them to learn complex patterns.

* **Learning Algorithm:** The perceptron learns by updating its weights according to the error between the predicted label and the ground-truth label. Rosenblatt's perceptron introduced the perceptron learning rule to guide this learning process.

<p align="center">
  <img src="https://sunlab.org/teaching/cse6250/spring2024/assets/img/perceptron.9d145786.jpg" alt="image as matrix" style="max-width: 100%; height: auto;">
</p>

### Multilayer Perceptrons

Multilayer Perceptrons (MLPs), also known as feedforward neural networks, are the simplest form of deep learning models. Their primary goal is to approximate a function $f^{*}$ that maps an input x to a target label y. For example, in supervised classification, this can be expressed as $y=f^{*}(x)$. A feedforward neural network defines a mapping $y=f^{*}(x,\theta)$
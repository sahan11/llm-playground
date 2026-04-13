import torch

def plot_3D_vec(x_coords, y_coords, z_coords, words):

    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    #Plot each point and annotate with each word 
    for x, y, z, word in zip(x_coords, y_coords, z_coords, words):
        ax.scatter(x, y, z)
        ax.text(x, y, z, word, fontsize=10)

    #Set labels for axes 
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    plt.title('3D plot of word embeddings')
    plt.show()

    # Create 3D plot with vectors from origin to each point, using different colors
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Define a list of colors for the vectors
    colors = ['r', 'g', 'b', 'c', 'm', 'y']

    # Plot each vector with a different color and annotate with the corresponding word
    for (x, y, z, word, color) in zip(x_coords, y_coords, z_coords, words, colors):
        # Draw vector from origin to the point (x, y, z) with specified color and smaller arrow length ratio
        ax.quiver(0, 0, 0, x, y, z, color=color, arrow_length_ratio=0.05)
        ax.text(x, y, z, word, fontsize=10, color=color)

    # Set labels for axes
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    # Set plot limits to keep arrows within the plot boundaries
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_zlim([0, 1])

    plt.title('3D Plot of Word Embeddings with Colored Vectors')
    plt.show()



def softmax_naive(x):
    return torch.exp(x) / torch.exp(x).sum(dim=0)


def main():
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89], # Your     (x^1)
        [0.55, 0.87, 0.66], # journey  (x^2)
        [0.57, 0.85, 0.64], # starts   (x^3)
        [0.22, 0.58, 0.33], # with     (x^4)
        [0.77, 0.25, 0.10], # one      (x^5)
        [0.05, 0.80, 0.55]] # step     (x^6)
    )

    #Corresponding words
    words = ['Your', 'journey', 'starts', 'with', 'one', 'step']
    x_coords = inputs[:, 0].numpy()
    y_coords = inputs[:, 1].numpy()
    z_coords = inputs[:, 2].numpy()

    # plot_3D_vec(x_coords, y_coords, z_coords, words)

    # query = inputs[1]
    # attn_scores_2 = torch.empty(inputs.shape[0])

    # for i, x_i in enumerate(inputs):
    #     attn_scores_2[i] = torch.dot(x_i, query)

    # print(attn_scores_2)

    #NORMALIZE the attention scores otherwise the attention metric becomes not to scale with other attentions or other parts of the model
    # attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
    # attn_weights_2_naive = softmax_naive(attn_scores_2)
    # attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
    # print(f"Attention scores (normalized): {attn_weights_2_tmp}")
    # print(f"Sum of normalized attention scores: {attn_weights_2_tmp.sum()}")
    # print(f"Attention scores (softmax naive): {attn_weights_2_naive}")
    # print(f"Sum of softmax_naive attention scores: {attn_weights_2_naive.sum()}")
    # print(f"Attention scores (softmax torch): {attn_weights_2}")
    # print(f"Sum of softmax_torch attention scores: {attn_weights_2.sum()}")

    # context_vec_2 = torch.zeros(query.shape)
    # for i, x_i in enumerate(inputs):
    #     context_vec_2 += attn_weights_2[i] * x_i

    # print(context_vec_2)

    #Instead we can just do the linear algebra to save us time and effort 

    attn_scores  = inputs @ inputs.T
    attn_weights = torch.softmax(attn_scores, dim=-1)
    all_context_vecs = attn_weights @ inputs

    print("=" * 55)
    print("  Simplified Self-Attention")
    print("=" * 55)
    print(f"  Input shape          : {inputs.shape}  (seq_len, emb_dim)")

    print("\n  --- Attention weights (softmax of inputs · inputs^T) ---")
    print(f"  Shape : {attn_weights.shape}  (each row sums to 1.0)")
    for i, (word, row) in enumerate(zip(words, attn_weights)):
        formatted = "  ".join(f"{v:.4f}" for v in row)
        print(f"  {word:<10} [{formatted}]")

    print("\n  --- Context vectors (attn_weights @ inputs) ---")
    print(f"  Shape : {all_context_vecs.shape}  (seq_len, emb_dim)")
    for word, vec in zip(words, all_context_vecs):
        print(f"  {word:<10} {vec.tolist()}")





if __name__ == "__main__":
    main()



    

    
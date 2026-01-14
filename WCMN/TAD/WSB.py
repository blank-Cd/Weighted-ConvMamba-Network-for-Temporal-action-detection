def mask_diagonal(A):
    """
    Scale the diagonal elements of the input matrix by 0.5.

    Args:
        A (torch.Tensor): Input matrix.

    Returns:
        torch.Tensor: Matrix with diagonal elements scaled by 0.5.
    """
    # Clone the input matrix to avoid in-place modification
    masked_A = torch.clone(A)

    # Get indices of the diagonal elements
    diagonal_indices = torch.arange(min(A.size(0), A.size(1)), device=A.device)

    # Scale diagonal elements by 0.5
    masked_A[diagonal_indices, diagonal_indices] *= 0.5

    return masked_A

import mlx.core as mx

def f(x):
    return mx.sum(x ** 2)

# Compute gradient using MLX function transformation
grad_f = mx.grad(f)

x = mx.array([1.0, 2.0, 3.0])
print("Value:", f(x))        # 14.0
print("Gradient:", grad_f(x)) # [2.0, 4.0, 6.0]


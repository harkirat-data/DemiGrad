def numerical_gradient(function, values, h = 1e-5):
    gradients = []

    for i in range(len(values)):

        positive = values.copy()
        negative = values.copy()

        positive[i] += h
        negative[i] -= h

        f_positive = function(positive)
        f_negative = function(negative)

        gradient = (f_positive - f_negative)/ (2*h)

        gradients.append(gradient)

    return gradients
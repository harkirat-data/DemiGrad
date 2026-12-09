import math

class TensorData:

    def __init__(self, data, shape):

        #Convert data into flat list
        self._storage = list(data)

        #store tensor shape
        self.shape = tuple(shape)

        #number of dimensions
        self.dims = len(self.shape)

        #calculate total number of elements
        self.size = 1

        for dim in self.shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                raise ValueError("Dimensions must be positive integers")
            self.size *= dim

        #validate storage size
        if len(self._storage) != self.size:
            raise ValueError(f"Storage size {len(self._storage)} does not match tensor size {self.size}")

        #calculate strides
        self.strides = self._calculate_strides()

    def _calculate_strides(self):

        strides = []
        for i in range(self.dims):
            stride = 1
            for j in range(i + 1, self.dims):
                stride *= self.shape[j]
            strides.append(stride)
        return tuple(strides)

    def index_to_position(self, index):
        if len(index) != self.dims:
            raise ValueError(f"Index {index} does not match tensor dimensions {self.dims}")

        position = 0
        for i in range(self.dims):
            if index[i] < 0 or index[i] >= self.shape[i]:
                raise IndexError(f"Index {index[i]} out of bounds for dimension {i} with size {self.shape[i]}")
            position += index[i] * self.strides[i]
        return position

    def get(self, index):
        position = self.index_to_position(index)
        return self._storage[position]

    def set(self, index, value):
        position = self.index_to_position(index)
        self._storage[position] = value

    def __repr__(self):

        return (
            f"TensorData(shape={self.shape}, strides={self.strides}, storage={self._storage})"
        )
    
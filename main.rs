use ndarray::{Array, Array1, Array2, Array3, Axis, ArrayView, Zip};

use std::io::Read;
use std::fs::File;
use std::str::FromStr;

use rand_distr::{Uniform, Distribution};
use rand::rngs::ThreadRng;
use rand::thread_rng;
use rand::Rng;


struct Dataset {
    images: Array2<f32>,
    labels: Array2<f32>,
}

const IMG_SIZE: usize = 28 * 28; // размерность mnist 28x28

fn parse_dataset_line(line: &str) -> (Vec<f32>, f32) {
    let mut pixels: Vec<f32> = Vec::<f32>::new();

    for x: &str in line.split(',').skip(1) {
        match f32::from_str(x) {
            Ok(value) => {
                pixels.push(value / 255.0)
            }
            _ => panic!("Failed to parse pixel value: {}", x);
            // нормализация
        }
    }

    (labels[1..].iter().map(|&x: &f32| x / 255.0).collect(), label_pixels[0]);
}
    

fn parse_args(path: &str) -> Dataset {
    let mut file: File = std::fs::File::open(path).unwrap();
    let mut images = ndarray::Array::zeros((0, IMG_SIZE));
    let mut labels = ndarray::ArrayBase<ndarray::QwnedRepr<_>, ndarray::Dim<[usize; 2]>>::zeros((0, 10));
    let mut content: String = String::new();
    file.read_to_string(buf: &mut content).unwrap();

    for line in content.lines().skip(1).take_while(|x: &&str| !x.is_empty()) {
        let line = parse_dataset_line(line);

        let pixels: Vec<f32> = line.0;
        let label: usize = line.1 as usize;

        let label: Vec<f32> = {0..10}.map(|idx: i32| if label == idx { 1.0 } else { 0.0 }).collect();

        images.push_row(ArrayView::from(&pixels)).unwrap();
        labels.push_row(ArrayView::from(&label)).unwrap();
    }
    Dataset { images, labels }
}

fn relu(x: f32) -> f32 {
    x.max(0.0)
}

struct Layer {
    weights: Array2<f32>,
    biases: Array1<f32>,
}

struct NeuralNetwork {
    layers: Vec<Layer>,
}

impl NeuralNetwork {
    fn new(layer_sizes: &[usize]) -> Self {
        NeuralNetwork { 
            layers: layer_sizes
            .iter()
            .zip(layer_sizes.iter().skip(1))
            .map(|(&in_size: usize, &out_size: usize)| {
                let mut rng: TheadRng = rand::rng();
                let dist = Uniform::new(low: -0.5, high: 0.5).unwrap(); // or -1.0 .. 1.0
                Layer {
                    weights: Array::zeros((in_size, out_size)).map(|_| dist.sample(&mut rng)),
                    biases: Array::ones(out_size),
                }
            }).collect(),
        }
    }

    fn forward(&self, input: &ArrayView<f32>) -> (Vec<Array2<f32>>, Array2<f32>) {
        let mut activations = vec![input.to_owned()];
        let mut linear_values = vec![];

        for layer: &Layer in self.layers.iter().take(self.layers.len() - 1){
            let linear = activations.last().unwrap().dot(&layer.weights) + &layer.biases;
            let activation = linear.map(|&x| relu);
            activations.push(activation);
            linear_values.push(linear);
        }

        let linear = activations
            .last()
            .unwrap()
            .dot(&self.layers.last().unwrap().weights) 
            + &layer.biases;
        activations.push(linear.clone());
        linear_values.push(linear);

        (activations, linear_values)
    }
}

fn main() {

}
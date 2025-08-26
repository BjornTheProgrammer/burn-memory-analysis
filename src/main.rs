use cap::Cap;

#[global_allocator]
pub static ALLOCATOR: Cap<std::alloc::System> = Cap::new(std::alloc::System, usize::max_value());

use burn::{backend::NdArray, tensor::Tensor};

use crate::model::{Model, ModelSegmentedLayerLoader};

mod model;

type Backend = NdArray<f32>;
type BackendDevice = <Backend as burn::tensor::backend::Backend>::Device;

fn check_segmented_loader() {
    let device = BackendDevice::default();
    let mut model_loader = ModelSegmentedLayerLoader::<Backend>::new(&device);

    let input = 0.0;

    // Run the model
    let output = run_segmented_model(&mut model_loader, &device, input);

    // Output the values
    match output.into_data().as_slice::<f32>() {
        Ok(slice) => println!("input: {} - output: {:?}", input, slice),
        Err(err) => core::panic!("err: {:?}", err),
    };
    println!(
        "max allocated with segmented Model loader: {:?}",
        ALLOCATOR.max_allocated()
    );
}

fn run_segmented_model<'a>(
    model: &mut ModelSegmentedLayerLoader<Backend>,
    device: &BackendDevice,
    input: f32,
) -> Tensor<Backend, 2> {
    // Define the tensor
    let input = Tensor::<Backend, 2>::from_floats([[input]], &device);

    // Run the model on the input
    let output = model.memory_efficient_forward(input, device);

    output.unwrap()
}

fn check_model_loader() {
    let device = BackendDevice::default();
    let model = Model::default();

    let input = 0.0;

    // Run the model
    let output = run_model(&model, &device, input);

    // Output the values
    match output.into_data().as_slice::<f32>() {
        Ok(slice) => println!("input: {} - output: {:?}", input, slice),
        Err(err) => core::panic!("err: {:?}", err),
    };

    println!("max allocated with Model: {:?}", ALLOCATOR.max_allocated());
}

fn run_model<'a>(model: &Model<NdArray>, device: &BackendDevice, input: f32) -> Tensor<Backend, 2> {
    // Define the tensor
    let input = Tensor::<Backend, 2>::from_floats([[input]], &device);

    // Run the model on the input
    let output = model.forward(input);

    output
}

fn main() {
    check_segmented_loader();
    check_model_loader();
}

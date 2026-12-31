use std::collections::HashMap;

use safetensors::tensor::TensorView;

use super::*;

const SMALL: Shape = Shape {
    width: 32,
    layers: 2,
    heads: 2,
    hidden: 64,
    dynamics: 0,
    spatial: false,
};

const SPATIAL_SMALL: Shape = Shape {
    width: 32,
    layers: 2,
    heads: 2,
    hidden: 96,
    dynamics: 0,
    spatial: true,
};

#[test]
fn diverged_weights_do_not_load() {
    let mut network = Network::random(SMALL, &mut Rng::with_seed(3));
    *network.weights.last_mut().unwrap() = f32::NAN;
    assert!(matches!(
        Network::decode(&network.encode()),
        Err(NetworkError::Diverged(_))
    ));
}

#[test]
fn geovit_round_trips_and_rejects_incompatible_metadata() {
    let mut rng = Rng::with_seed(11);
    let net = Network::random(SPATIAL_SMALL, &mut rng);
    let encoded = net.encode();
    let loaded = Network::decode(&encoded).unwrap();
    assert_eq!(loaded.shape(), SPATIAL_SMALL);
    assert_eq!(loaded.schema(), ObservationSchema::SeatTiePriority);

    let legacy = net.with_schema(ObservationSchema::LegacyTurnLog);
    let loaded_legacy = Network::decode(&legacy.encode()).unwrap();
    assert_eq!(loaded_legacy.schema(), ObservationSchema::LegacyTurnLog);

    // Shift equivariance on interior tokens (3,3) -> (4,4).
    let mut inp1 = vec![0.0_f32; TOKENS * INPUTS];
    let mut inp2 = vec![0.0_f32; TOKENS * INPUTS];
    let (t1, t2) = (3 * 8 + 3, 4 * 8 + 4);
    for i in 0..INPUTS {
        let v = rng.f32() - 0.5;
        inp1[t1 * INPUTS + i] = v;
        inp2[t2 * INPUTS + i] = v;
    }
    let y1 = loaded.forward(&inp1);
    let y2 = loaded.forward(&inp2);
    for o in 0..OUTPUTS {
        assert!(
            (y1[t1 * OUTPUTS + o] - y2[t2 * OUTPUTS + o]).abs() < 1e-5,
            "shift mismatch at output {o}"
        );
    }

    // Incompatible obs tag or input width must be rejected loudly.
    let mut bad_obs = HashMap::from([
        ("format".to_owned(), "v2".to_owned()),
        ("obs".to_owned(), "v99".to_owned()),
        ("inputs".to_owned(), INPUTS.to_string()),
        ("width".to_owned(), "32".to_owned()),
        ("layers".to_owned(), "2".to_owned()),
        ("heads".to_owned(), "2".to_owned()),
        ("hidden".to_owned(), "64".to_owned()),
    ]);
    let bad = safetensors::serialize(
        std::iter::empty::<(&str, TensorView<'_>)>(),
        Some(bad_obs.clone()),
    )
    .unwrap();
    assert!(matches!(
        Network::decode(&bad),
        Err(NetworkError::Incompatible(_))
    ));
    bad_obs.insert("obs".to_owned(), "v3".to_owned());
    bad_obs.insert("inputs".to_owned(), "320".to_owned());
    let bad_in =
        safetensors::serialize(std::iter::empty::<(&str, TensorView<'_>)>(), Some(bad_obs))
            .unwrap();
    assert!(matches!(
        Network::decode(&bad_in),
        Err(NetworkError::Incompatible(_))
    ));
}

#[test]
fn a_saved_network_answers_the_same() {
    let mut rng = Rng::with_seed(2);
    let network = Network::random(SMALL, &mut rng);
    let inputs: Vec<f32> = (0..TOKENS * INPUTS).map(|_| rng.f32()).collect();
    let loaded = Network::decode(&network.encode()).unwrap();
    assert_eq!(loaded.shape(), SMALL);
    assert_eq!(network.forward(&inputs), loaded.forward(&inputs));
    Network::decode(&network.encode()[..100]).unwrap_err();
}

#[test]
fn a_network_without_dynamics_is_the_one_before_them() {
    let network = Network::random(SMALL, &mut Rng::with_seed(3));
    let imagining = network.with_dynamics(1, &mut Rng::with_seed(4));
    let answering = imagining.without_dynamics();
    assert_eq!(answering.shape(), network.shape());
    assert_eq!(answering.weights(), network.weights());
}

#[test]
fn a_batch_answers_like_single_boards() {
    let mut rng = Rng::with_seed(9);
    let network = Network::random(SMALL, &mut rng);
    let b0: Vec<f32> = (0..TOKENS * INPUTS).map(|_| rng.f32()).collect();
    let b1: Vec<f32> = (0..TOKENS * INPUTS).map(|_| rng.f32()).collect();
    let mut both = b0.clone();
    both.extend_from_slice(&b1);
    let batched = Evaluator::forward_batch(&network, &both, 2);
    let single0 = network.forward(&b0);
    let single1 = network.forward(&b1);
    for (a, b) in batched[..TOKENS * OUTPUTS].iter().zip(&single0) {
        assert!((a - b).abs() < 1e-4);
    }
    for (a, b) in batched[TOKENS * OUTPUTS..].iter().zip(&single1) {
        assert!((a - b).abs() < 1e-4);
    }
}

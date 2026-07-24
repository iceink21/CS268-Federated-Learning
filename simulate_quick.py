"""Small bounded-data smoke simulation for installation checks."""

from simulate import main


if __name__ == "__main__":
    main(
        default_rounds=1,
        default_clients=2,
        default_local_epochs=1,
        default_batch_size=128,
        default_max_train_samples=512,
        default_max_validation_samples=128,
        default_max_test_samples=512,
    )

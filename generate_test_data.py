from data.simulator import write_sample_csv


if __name__ == "__main__":
    output_path = "data/test_data.csv"
    write_sample_csv(output_path, num_frames=300, num_targets=5)
    print(f"Sample data generated: {output_path}")
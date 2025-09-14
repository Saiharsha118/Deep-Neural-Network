// Testbench for NeuralNetwork module
module NeuralNetwork_tb;
    reg clk;
    reg rst;

    // Flattened input vector: 5 inputs × 16 bits = 80 bits
    reg signed [79:0] input_data_flat;

    // Memory arrays for weights and biases
    // 5 inputs-(40-20-7-5)-1 output structure => 1180 weights, 73 biases
    reg signed [15:0] all_weights [0:1179];
    reg signed [15:0] all_biases  [0:72];


    wire signed [15:0] output_data;

    integer i;

    // Instantiate the NeuralNetwork module
    NeuralNetwork uut (
        .clk(clk),
        .rst(rst),
        .input_data(input_data_flat),
        .all_weights(all_weights),
        .all_biases(all_biases),
        .output_data(output_data)
    );

    // Clock generation: Toggle every 5 time units (10 time unit period)
    always #5 clk = ~clk;

    initial begin
        // Initial values
        clk = 0;
        rst = 1;
        #10 rst = 0;  // Deassert reset after 10 time units

        // Load weights and biases from external hex files
        $readmemh("weights_hex40", all_weights);
        $readmemh("biases_hex40", all_biases);

        // Initialize 5 input neurons to 0
        for (i = 0; i < 5; i = i + 1) begin
            input_data_flat[(i+1)*16-1 -: 16] = 16'd0;
        end

      // We have given random inputs here but if u have huge number of inputs you can use readmemh function to read these just like we did for weights and biases.

        #100; // Wait for a few clock cycles
        $finish; // Terminate simulation
    end

    // Print output at every positive clock edge
    always @(posedge clk) begin
        $display("Time: %t, Output: %d", $time, output_data); // Show time and output value
    end

endmodule

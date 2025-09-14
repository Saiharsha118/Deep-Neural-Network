// Top-level Neural Network module
module NeuralNetwork (
    input clk,
    input rst,
    input signed [79:0] input_data,  // 5 inputs, each 16-bit = 80-bit total
    input signed [15:0] all_weights [0:1179], // Flat array of all weights: 5-40-20-7-5-1 network = 1180 weights
    input signed [15:0] all_biases  [0:72],   // Flat array of all biases for each layer: 73 total
    output reg signed [15:0] output_data      // Final output of the neural network
);

    // Internal signals to carry outputs from each layer
    wire signed [639:0] layer1_out; // 40 neurons * 16-bit = 640 bits
    wire signed [319:0] layer2_out; // 20 neurons * 16-bit
    wire signed [111:0] layer3_out; // 7 neurons * 16-bit
    wire signed [79:0]  layer4_out; // 5 neurons * 16-bit
    wire signed [15:0]  final_output; // Single output neuron

    // Offsets to slice weights and biases for each layer
    localparam W1_OFFSET = 0;
    localparam B1_OFFSET = 0;
    localparam W2_OFFSET = 200;   // 5x40 = 200
    localparam B2_OFFSET = 40;    // Biases after 40 for layer 1
    localparam W3_OFFSET = 1000;  // 40x20 = 800 + 200 from before
    localparam B3_OFFSET = 60;
    localparam W4_OFFSET = 1140;  // 20x7 = 140
    localparam B4_OFFSET = 67;
    localparam W5_OFFSET = 1175;  // 7x5 = 35
    localparam B5_OFFSET = 72;    // Last 1 bias for final layer

    // Layer 1: Fully connected layer from 5 inputs to 40 neurons with ReLU activation
    NeuralLayer #(.IN_SIZE(5), .OUT_SIZE(40)) layer1 (
        .clk(clk), .rst(rst),
        .inputs(input_data),
        .weights(all_weights[W1_OFFSET +: 200]),
        .biases(all_biases[B1_OFFSET +: 40]),
        .outputs(layer1_out)
    );

    // Layer 2: 40 -> 20 (ReLU)
    NeuralLayer #(.IN_SIZE(40), .OUT_SIZE(20)) layer2 (
        .clk(clk), .rst(rst),
        .inputs(layer1_out),
        .weights(all_weights[W2_OFFSET +: 800]),
        .biases(all_biases[B2_OFFSET +: 20]),
        .outputs(layer2_out)
    );

    // Layer 3: 20 -> 7 (ReLU)
    NeuralLayer #(.IN_SIZE(20), .OUT_SIZE(7)) layer3 (
        .clk(clk), .rst(rst),
        .inputs(layer2_out),
        .weights(all_weights[W3_OFFSET +: 140]),
        .biases(all_biases[B3_OFFSET +: 7]),
        .outputs(layer3_out)
    );

    // Layer 4: 7 -> 5 (ReLU)
    NeuralLayer #(.IN_SIZE(7), .OUT_SIZE(5)) layer4 (
        .clk(clk), .rst(rst),
        .inputs(layer3_out),
        .weights(all_weights[W4_OFFSET +: 35]),
        .biases(all_biases[B4_OFFSET +: 5]),
        .outputs(layer4_out)
    );

    // Final Output Layer: 5 -> 1 with Sigmoid activation
    NeuralLayer_Sigmoid #(.IN_SIZE(5), .OUT_SIZE(1)) final_layer (
        .clk(clk), .rst(rst),
        .inputs(layer4_out),
        .weights(all_weights[W5_OFFSET +: 5]),
        .biases(all_biases[B5_OFFSET]),
        .outputs(final_output)
    );

    // Output register latch
    always @(posedge clk or posedge rst) begin
        if (rst)
            output_data <= 0;
        else
            output_data <= final_output;
    end
endmodule

// Fully connected neural layer with ReLU activation
module NeuralLayer #(parameter IN_SIZE = 10, OUT_SIZE = 10) (
    input clk,
    input rst,
    input signed [(IN_SIZE*16)-1:0] inputs,
    input signed [15:0] weights [0:IN_SIZE*OUT_SIZE-1],
    input signed [15:0] biases [0:OUT_SIZE-1],
    output reg signed [(OUT_SIZE*16)-1:0] outputs
);
    integer i, j;
    reg signed [31:0] temp;

    always @(posedge clk or posedge rst) begin
        if (rst)
            outputs <= 0;
        else begin
            for (i = 0; i < OUT_SIZE; i = i + 1) begin
                temp = biases[i]; // Start with bias
                for (j = 0; j < IN_SIZE; j = j + 1) begin
                    // Multiply input by corresponding weight and scale (Q8.8 format)
                    temp = temp + ((weights[i*IN_SIZE + j] * inputs[j*16 +: 16]) >>> 8);
                end
                // Apply ReLU activation
                outputs[i*16 +: 16] <= (temp > 0) ? temp[15:0] : 16'd0;
            end
        end
    end
endmodule

// Fully connected neural layer with Sigmoid activation
module NeuralLayer_Sigmoid #(parameter IN_SIZE = 5, OUT_SIZE = 3) (
    input clk,
    input rst,
    input signed [(IN_SIZE*16)-1:0] inputs,
    input signed [15:0] weights [0:IN_SIZE*OUT_SIZE-1],
    input signed [15:0] biases [0:OUT_SIZE-1],
    output reg signed [(OUT_SIZE*16)-1:0] outputs
);
    integer i, j;
    reg signed [31:0] temp;

    always @(posedge clk or posedge rst) begin
        if (rst)
            outputs <= 0;
        else begin
            for (i = 0; i < OUT_SIZE; i = i + 1) begin
                temp = biases[i]; // Start with bias
                for (j = 0; j < IN_SIZE; j = j + 1) begin
                    // Multiply input by weight and scale (Q8.8 format)
                    temp = temp + ((weights[i*IN_SIZE + j] * inputs[j*16 +: 16]) >>> 8);
                end
                // Apply approximate sigmoid function
                outputs[i*16 +: 16] <= sigmoid_approx(temp[15:0]);
            end
        end
    end

    // Approximate sigmoid function using linear segments
    function signed [15:0] sigmoid_approx(input signed [15:0] x);
        begin
            if (x > 16'd2048)
                sigmoid_approx = 16'd32767; // ~1.0 in Q1.15
            else if (x < -16'd2048)
                sigmoid_approx = 16'd0;     // ~0.0
            else
                // Linear interpolation between 0 and 1
                sigmoid_approx = (x * 16'd16384) / 16'd2048 + 16'd16384;
        end
    endfunction
endmodule

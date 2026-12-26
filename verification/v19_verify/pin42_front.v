// Digital DVP pin experiment. No project/bitstream enable path.
`ifdef PIN42_DIGITAL_ONLY
`ifndef SYNTHESIS
// reset is reset_v8's asynchronously asserted, PCLK-released reset.
// The first capture stage has no reset, enable or combinational D logic.
module pin42_front #(parameter integer DATA_BITS=8) (
    input wire pclk, reset, vsync, href,
    input wire [DATA_BITS-1:0] din,
    output wire vs_q, href_q,
    output wire [DATA_BITS-1:0] dout
);
    (* syn_preserve=1 *) reg [DATA_BITS+1:0] pins;
    reg primed;
    always @(posedge pclk)
        pins <= {vsync,href,din};
    always @(posedge pclk or posedge reset)
        if (reset) primed <= 1'b0;
        else primed <= 1'b1;
    // Only controls mask the bubble. Bytes in the bubble are never valid.
    assign {vs_q,href_q} = pins[DATA_BITS+1:DATA_BITS] & {2{primed}};
    assign dout = pins[DATA_BITS-1:0];
endmodule
`endif
`endif

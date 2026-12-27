// One instance per camera. Bind pins[9:0] directly to VS, HREF and D[7:0].
// This is a synchronous 2-stage sampler in *one* source clock domain.
// Existing asynchronous consumers keep their own synchronizers.
module osh4_dvp_io_v20(
    input  wire       pclk,
    input  wire [9:0] pins,
    output wire [9:0] aligned
);
    // ADS UG990102 section 8.2.25. No reset, CE, inversion or logic between
    // the package pin and the first data input. Confirm all 10 IO registers
    // in the post-route IO report, not just the presence of the attribute.
    reg [9:0] pad_q /* synthesis syn_useioff=1 */;
    reg [9:0] hub_q /* synthesis syn_preserve=1 */;
    always @(posedge pclk) begin
        pad_q <= pins;
        hub_q <= pad_q;
    end
    // Downstream row and format receivers already mask their first three
    // PCLK edges on reset release. Don't reset or gate individual bytes.
    assign aligned = hub_q;
endmodule

// =====================================================================
// dbg_uart —— 串口状态输出（115200 8N1）
//   A/B: bytes hdr done crc pix rdy
//   I=init
// =====================================================================
`timescale 1ns / 1ps
module dbg_uart (
    input  wire        clk,
    input  wire        rst_n,
    input  wire [31:0] a_bytes, a_hdr, a_done, a_crc, a_pix,
    input  wire [31:0] b_bytes, b_hdr, b_done, b_crc, b_pix,
    input  wire        a_rdy, b_rdy, init,
    output wire        tx
);
    localparam LEN = 159;

    reg [7:0] msg [0:255];
    initial begin
        msg[  0] = 8'h41;
        msg[  1] = 8'h20;
        msg[  2] = 8'h62;
        msg[  3] = 8'h79;
        msg[  4] = 8'h74;
        msg[  5] = 8'h65;
        msg[  6] = 8'h73;
        msg[  7] = 8'h3D;
        msg[  8] = 8'h87;
        msg[  9] = 8'h86;
        msg[ 10] = 8'h85;
        msg[ 11] = 8'h84;
        msg[ 12] = 8'h83;
        msg[ 13] = 8'h82;
        msg[ 14] = 8'h81;
        msg[ 15] = 8'h80;
        msg[ 16] = 8'h20;
        msg[ 17] = 8'h68;
        msg[ 18] = 8'h64;
        msg[ 19] = 8'h72;
        msg[ 20] = 8'h3D;
        msg[ 21] = 8'h8F;
        msg[ 22] = 8'h8E;
        msg[ 23] = 8'h8D;
        msg[ 24] = 8'h8C;
        msg[ 25] = 8'h8B;
        msg[ 26] = 8'h8A;
        msg[ 27] = 8'h89;
        msg[ 28] = 8'h88;
        msg[ 29] = 8'h20;
        msg[ 30] = 8'h64;
        msg[ 31] = 8'h6F;
        msg[ 32] = 8'h6E;
        msg[ 33] = 8'h65;
        msg[ 34] = 8'h3D;
        msg[ 35] = 8'h97;
        msg[ 36] = 8'h96;
        msg[ 37] = 8'h95;
        msg[ 38] = 8'h94;
        msg[ 39] = 8'h93;
        msg[ 40] = 8'h92;
        msg[ 41] = 8'h91;
        msg[ 42] = 8'h90;
        msg[ 43] = 8'h20;
        msg[ 44] = 8'h63;
        msg[ 45] = 8'h72;
        msg[ 46] = 8'h63;
        msg[ 47] = 8'h3D;
        msg[ 48] = 8'h9F;
        msg[ 49] = 8'h9E;
        msg[ 50] = 8'h9D;
        msg[ 51] = 8'h9C;
        msg[ 52] = 8'h9B;
        msg[ 53] = 8'h9A;
        msg[ 54] = 8'h99;
        msg[ 55] = 8'h98;
        msg[ 56] = 8'h20;
        msg[ 57] = 8'h70;
        msg[ 58] = 8'h69;
        msg[ 59] = 8'h78;
        msg[ 60] = 8'h3D;
        msg[ 61] = 8'hA7;
        msg[ 62] = 8'hA6;
        msg[ 63] = 8'hA5;
        msg[ 64] = 8'hA4;
        msg[ 65] = 8'hA3;
        msg[ 66] = 8'hA2;
        msg[ 67] = 8'hA1;
        msg[ 68] = 8'hA0;
        msg[ 69] = 8'h20;
        msg[ 70] = 8'h72;
        msg[ 71] = 8'h64;
        msg[ 72] = 8'h79;
        msg[ 73] = 8'h3D;
        msg[ 74] = 8'hA8;
        msg[ 75] = 8'h0D;
        msg[ 76] = 8'h0A;
        msg[ 77] = 8'h42;
        msg[ 78] = 8'h20;
        msg[ 79] = 8'h62;
        msg[ 80] = 8'h79;
        msg[ 81] = 8'h74;
        msg[ 82] = 8'h65;
        msg[ 83] = 8'h73;
        msg[ 84] = 8'h3D;
        msg[ 85] = 8'hC7;
        msg[ 86] = 8'hC6;
        msg[ 87] = 8'hC5;
        msg[ 88] = 8'hC4;
        msg[ 89] = 8'hC3;
        msg[ 90] = 8'hC2;
        msg[ 91] = 8'hC1;
        msg[ 92] = 8'hC0;
        msg[ 93] = 8'h20;
        msg[ 94] = 8'h68;
        msg[ 95] = 8'h64;
        msg[ 96] = 8'h72;
        msg[ 97] = 8'h3D;
        msg[ 98] = 8'hCF;
        msg[ 99] = 8'hCE;
        msg[100] = 8'hCD;
        msg[101] = 8'hCC;
        msg[102] = 8'hCB;
        msg[103] = 8'hCA;
        msg[104] = 8'hC9;
        msg[105] = 8'hC8;
        msg[106] = 8'h20;
        msg[107] = 8'h64;
        msg[108] = 8'h6F;
        msg[109] = 8'h6E;
        msg[110] = 8'h65;
        msg[111] = 8'h3D;
        msg[112] = 8'hD7;
        msg[113] = 8'hD6;
        msg[114] = 8'hD5;
        msg[115] = 8'hD4;
        msg[116] = 8'hD3;
        msg[117] = 8'hD2;
        msg[118] = 8'hD1;
        msg[119] = 8'hD0;
        msg[120] = 8'h20;
        msg[121] = 8'h63;
        msg[122] = 8'h72;
        msg[123] = 8'h63;
        msg[124] = 8'h3D;
        msg[125] = 8'hDF;
        msg[126] = 8'hDE;
        msg[127] = 8'hDD;
        msg[128] = 8'hDC;
        msg[129] = 8'hDB;
        msg[130] = 8'hDA;
        msg[131] = 8'hD9;
        msg[132] = 8'hD8;
        msg[133] = 8'h20;
        msg[134] = 8'h70;
        msg[135] = 8'h69;
        msg[136] = 8'h78;
        msg[137] = 8'h3D;
        msg[138] = 8'hE7;
        msg[139] = 8'hE6;
        msg[140] = 8'hE5;
        msg[141] = 8'hE4;
        msg[142] = 8'hE3;
        msg[143] = 8'hE2;
        msg[144] = 8'hE1;
        msg[145] = 8'hE0;
        msg[146] = 8'h20;
        msg[147] = 8'h72;
        msg[148] = 8'h64;
        msg[149] = 8'h79;
        msg[150] = 8'h3D;
        msg[151] = 8'hE8;
        msg[152] = 8'h0D;
        msg[153] = 8'h0A;
        msg[154] = 8'h49;
        msg[155] = 8'h3D;
        msg[156] = 8'hB0;
        msg[157] = 8'h0D;
        msg[158] = 8'h0A;
        msg[159] = 8'h00;
        msg[160] = 8'h00;
        msg[161] = 8'h00;
        msg[162] = 8'h00;
        msg[163] = 8'h00;
        msg[164] = 8'h00;
        msg[165] = 8'h00;
        msg[166] = 8'h00;
        msg[167] = 8'h00;
        msg[168] = 8'h00;
        msg[169] = 8'h00;
        msg[170] = 8'h00;
        msg[171] = 8'h00;
        msg[172] = 8'h00;
        msg[173] = 8'h00;
        msg[174] = 8'h00;
        msg[175] = 8'h00;
        msg[176] = 8'h00;
        msg[177] = 8'h00;
        msg[178] = 8'h00;
        msg[179] = 8'h00;
        msg[180] = 8'h00;
        msg[181] = 8'h00;
        msg[182] = 8'h00;
        msg[183] = 8'h00;
        msg[184] = 8'h00;
        msg[185] = 8'h00;
        msg[186] = 8'h00;
        msg[187] = 8'h00;
        msg[188] = 8'h00;
        msg[189] = 8'h00;
        msg[190] = 8'h00;
        msg[191] = 8'h00;
        msg[192] = 8'h00;
        msg[193] = 8'h00;
        msg[194] = 8'h00;
        msg[195] = 8'h00;
        msg[196] = 8'h00;
        msg[197] = 8'h00;
        msg[198] = 8'h00;
        msg[199] = 8'h00;
        msg[200] = 8'h00;
        msg[201] = 8'h00;
        msg[202] = 8'h00;
        msg[203] = 8'h00;
        msg[204] = 8'h00;
        msg[205] = 8'h00;
        msg[206] = 8'h00;
        msg[207] = 8'h00;
        msg[208] = 8'h00;
        msg[209] = 8'h00;
        msg[210] = 8'h00;
        msg[211] = 8'h00;
        msg[212] = 8'h00;
        msg[213] = 8'h00;
        msg[214] = 8'h00;
        msg[215] = 8'h00;
        msg[216] = 8'h00;
        msg[217] = 8'h00;
        msg[218] = 8'h00;
        msg[219] = 8'h00;
        msg[220] = 8'h00;
        msg[221] = 8'h00;
        msg[222] = 8'h00;
        msg[223] = 8'h00;
        msg[224] = 8'h00;
        msg[225] = 8'h00;
        msg[226] = 8'h00;
        msg[227] = 8'h00;
        msg[228] = 8'h00;
        msg[229] = 8'h00;
        msg[230] = 8'h00;
        msg[231] = 8'h00;
        msg[232] = 8'h00;
        msg[233] = 8'h00;
        msg[234] = 8'h00;
        msg[235] = 8'h00;
        msg[236] = 8'h00;
        msg[237] = 8'h00;
        msg[238] = 8'h00;
        msg[239] = 8'h00;
        msg[240] = 8'h00;
        msg[241] = 8'h00;
        msg[242] = 8'h00;
        msg[243] = 8'h00;
        msg[244] = 8'h00;
        msg[245] = 8'h00;
        msg[246] = 8'h00;
        msg[247] = 8'h00;
        msg[248] = 8'h00;
        msg[249] = 8'h00;
        msg[250] = 8'h00;
        msg[251] = 8'h00;
        msg[252] = 8'h00;
        msg[253] = 8'h00;
        msg[254] = 8'h00;
        msg[255] = 8'h00;
    end

    reg [7:0]  idx;
    reg [2:0]  st;
    reg [31:0] gap;
    reg        send;
    reg [7:0]  tdata;
    wire       busy;

    uart_tx u_tx (.clk(clk), .rst_n(rst_n), .data(tdata), .send(send), .tx(tx), .busy(busy));

    reg [7:0]  rom_byte;
    reg        is_ph_r, chan_r;
    reg [2:0]  field_r, nib_r;
    reg [31:0] val_r;

    wire [7:0]  b     = rom_byte;
    wire        is_ph = rom_byte[7];
    wire        chan  = rom_byte[6];
    wire [2:0]  field = rom_byte[5:3];
    wire [2:0]  nib   = rom_byte[2:0];

    reg [31:0] val;
    always @(*) begin
        case ({chan, field})
            {1'b0, 3'd0}: val = a_bytes;
            {1'b0, 3'd1}: val = a_hdr;
            {1'b0, 3'd2}: val = a_done;
            {1'b0, 3'd3}: val = a_crc;
            {1'b0, 3'd4}: val = a_pix;
            {1'b0, 3'd5}: val = {31'd0, a_rdy};
            {1'b0, 3'd6}: val = {31'd0, init};
            {1'b1, 3'd0}: val = b_bytes;
            {1'b1, 3'd1}: val = b_hdr;
            {1'b1, 3'd2}: val = b_done;
            {1'b1, 3'd3}: val = b_crc;
            {1'b1, 3'd4}: val = b_pix;
            {1'b1, 3'd5}: val = {31'd0, b_rdy};
            default:      val = 32'd0;
        endcase
    end

    wire [3:0] nibval = val_r >> {nib_r, 2'b00};
    wire [7:0] hexasc = (nibval < 4'd10) ? (8'h30 + {4'd0, nibval}) : (8'h37 + {4'd0, nibval});

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            idx <= 8'd0; st <= 3'd0; gap <= 32'd0; send <= 1'b0; tdata <= 8'd0;
            rom_byte <= 8'd0; is_ph_r <= 1'b0; chan_r <= 1'b0; field_r <= 3'd0; nib_r <= 3'd0; val_r <= 32'd0;
        end else begin
            send <= 1'b0;
            case (st)
                3'd0: begin
                    if (!busy) begin rom_byte <= msg[idx]; st <= 3'd1; end
                end
                3'd1: begin
                    is_ph_r <= rom_byte[7]; chan_r <= rom_byte[6];
                    field_r <= rom_byte[5:3]; nib_r <= rom_byte[2:0];
                    val_r <= val;
                    st <= 3'd2;
                end
                3'd2: begin
                    tdata <= is_ph_r ? hexasc : rom_byte;
                    send  <= 1'b1;
                    st    <= 3'd3;
                end
                3'd3: st <= 3'd4;
                3'd4: begin
                    if (!busy) begin
                        if (idx == LEN - 1) begin idx <= 8'd0; gap <= 32'd0; st <= 3'd5; end
                        else begin idx <= idx + 1'b1; st <= 3'd0; end
                    end
                end
                3'd5: begin
                    if (gap >= 32'd100_000_000) st <= 3'd0;
                    else gap <= gap + 1'b1;
                end
                default: st <= 3'd0;
            endcase
        end
    end

endmodule

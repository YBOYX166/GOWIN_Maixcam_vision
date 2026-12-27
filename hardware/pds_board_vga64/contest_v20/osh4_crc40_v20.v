// Parallel reflected CRC32 of a 5-byte word, low byte first.
// One row per output bit of 40 steps with polynomial 0xedb88320.
// Each mask column is the response to the corresponding basis vector
// of {word,seed}. The frame starts at 0xffffffff and ends with ~crc.
module osh4_crc40_v20(input wire [31:0] seed, input wire [39:0] word,
                       output wire [31:0] result);
    wire [71:0] v={word,seed};
    assign result[0]=^(v & 72'h04d101df48d101df48);
    assign result[1]=^(v & 72'h09a203be90a203be90);
    assign result[2]=^(v & 72'h1344077d2044077d20);
    assign result[3]=^(v & 72'h26880efa40880efa40);
    assign result[4]=^(v & 72'h4d101df481101df481);
    assign result[5]=^(v & 72'h9a203be903203be903);
    assign result[6]=^(v & 72'h3091760d4e91760d4e);
    assign result[7]=^(v & 72'h6122ec1a9d22ec1a9d);
    assign result[8]=^(v & 72'hc245d8353b45d8353b);
    assign result[9]=^(v & 72'h805ab1b53e5ab1b53e);
    assign result[10]=^(v & 72'h046462b5346462b534);
    assign result[11]=^(v & 72'h08c8c56a69c8c56a69);
    assign result[12]=^(v & 72'h11918ad4d2918ad4d2);
    assign result[13]=^(v & 72'h232315a9a52315a9a5);
    assign result[14]=^(v & 72'h46462b534a462b534a);
    assign result[15]=^(v & 72'h8c8c56a6948c56a694);
    assign result[16]=^(v & 72'h1dc9ac9260c9ac9260);
    assign result[17]=^(v & 72'h3b935924c0935924c0);
    assign result[18]=^(v & 72'h7726b2498026b24980);
    assign result[19]=^(v & 72'hee4d6493004d649300);
    assign result[20]=^(v & 72'hd84bc8f9484bc8f948);
    assign result[21]=^(v & 72'hb446902dd946902dd9);
    assign result[22]=^(v & 72'h6c5c2184fb5c2184fb);
    assign result[23]=^(v & 72'hd8b84309f6b84309f6);
    assign result[24]=^(v & 72'hb5a187cca5a187cca5);
    assign result[25]=^(v & 72'h6f920e4602920e4602);
    assign result[26]=^(v & 72'hdf241c8c05241c8c05);
    assign result[27]=^(v & 72'hba9938c7439938c743);
    assign result[28]=^(v & 72'h71e37051cfe37051cf);
    assign result[29]=^(v & 72'he3c6e0a39fc6e0a39f);
    assign result[30]=^(v & 72'hc35cc098765cc09876);
    assign result[31]=^(v & 72'h826880efa46880efa4);
endmodule

"""Derive a pin-only fault driver. No RTL, model or production switch is modified."""
from speed48_trace import check, edit

# CLI is private to this fixture. fault 6 means cancellation of frame 6
# because the right eye never provided its next (physical frame 7) closing VS.
CASES = {"row239": (7, 239), "gap": (6, 0), "reset": (0, 0),
         "row0": (7, 0), "row479": (7, 479)}
RESET_AT, RESTART = 2328480, 2330100  # System clock ticks from the first rising edge.


def transform(body):
    """Keep all five timebases, all pin consumers and the original model instance."""
    def change(old, new):
        nonlocal body
        body = edit(body, old.encode("ascii"), new.encode("ascii"))

    change("vs=(row<2);", r"""const bool missing=broken==6 && frame+1==7 && eye==1;
        vs=(row<2 && !missing);""")
    change("unsigned width=((frame+1==broken)", "unsigned width=(broken==7&&(frame+1==broken)")
    change("if(capture&&row>=6", "if(!missing&&capture&&row>=6")
    change("count=measured+3", "count=measured+10")
    change("short-line physical frame, image row", "fixture selector, image row")
    change('need((measured==5||measured==50)&&phase==71&&skew==-104&&!fault&&!damage_row,"parameters");',
           r"""const bool gap=fault==6, reset_case=fault==0;
    need(measured==5&&phase==71&&skew==-104&&
         ((fault==7&&(damage_row==0||damage_row==239||damage_row==479))||
          ((gap||reset_case)&&damage_row==0)),"parameters");""")
    change("const unsigned target=measured;", r"""// Five *post-incident* successes. Never count a discarded prefix.
    const unsigned target=measured+(gap?1:(damage?2:0));
    unsigned tails=0,ordinal=0,owned=0,pre_inputs=0,pre_launches=0;
    const Time prelude=reset_case?SYS*2330100:0;
    const Time assert_at=SYS*2328480;
    static_assert((SYS*2330100)%TX==0&&(SYS*2330100)%DVP==0&&(SYS*2330100)%PIX==0,
                  "restart phase mismatch");""")
    change("Time limit=start2+", "Time limit=prelude+start2+")
    change("if(cs)d.rstn=ticks>=SYS*40;", r"""// Assert external reset with a real frame open. No deletion,
        // construction or clock realignment of the model is permitted.
        const bool pre=ticks<prelude;
        if(prelude && ticks==prelude){
            need(cs && !d.rstn && !d.o_ok && !d.o_lost && !d.o_published && !d.o_live &&
                 !d.o_pair_id && !d.o_c1_fcnt && !d.o_c2_fcnt && !d.o_rate && !d.o_permit &&
                 !d.err && !d.o_faults && !d.queue_rejects && !d.drop_count &&
                 !d.o_tx_en && !d.occupancy && !d.ticket && !d.fire && !d.depth &&
                 pre_inputs>0 && pre_inputs<N && pre_launches==1,"unclean reset");
            std::fprintf(stderr,"RESET %llu %llu %u %u\n",(unsigned long long)assert_at/SYS,
                         (unsigned long long)prelude/SYS,pre_launches,pre_inputs);
            left=Camera{};right=Camera{};mac_clocks=0;
        }
        const Time local=pre?ticks:ticks-prelude;
        if(cs)d.rstn=local>=SYS*40&&(!pre||ticks<assert_at);""")
    change("left.drive(ticks>=start1", "left.drive(local>=start1")
    change("right.drive(ticks>=start2", "right.drive(local>=start2")
    change("if(cs&&d.rstn&&ticks>START){", r"""if(pre&&cs&&d.rstn&&ticks>START){
            need(!d.err&&!d.o_committed&&!d.abort_frame,"pre-reset incident");
            if(d.launch){
                need(d.admitted_id==5&&d.o_rate&&d.o_vts_locked&&d.o_permit,"pre-reset admission");
                pre_launches++;
            }
            if(d.fire){
                need(pre_launches==1&&pre_inputs<N&&d.raw_in==expected[pre_inputs],"pre-reset pixel");
                pre_inputs++;
            }
        }
        if(!pre&&cs&&d.rstn&&local>START){""")
    change("if(d.err!=(abort_count?2:0)||", r"""const unsigned stale=d.rootp->tb_dvp_v11__DOT__u_pts__DOT__stat_stale_drops;
            need(stale<=unsigned(gap)&&(!stale||abort_count)&&(!gap||d.o_pair_id<7||stale==1),
                 "unexpected unpaired camera event");
            if(d.err!=((abort_count?2:0)|stale)||""")
    change("if(d.drop_count || !damage_row)", "if(d.drop_count || !owned)")
    change("need(d.drop_reason==(damage_row?4:0)", "need(d.drop_count==owned&&d.drop_reason==(owned?4:0)")
    change("need(!inframe&&d.admitted_id==WARM+launched+1", r"""const unsigned skip=gap&&launched>=2?4:0;
                need(!inframe&&d.admitted_id==WARM+launched+1+skip""")
    change("current=launched++;", "current=skip+launched++;")
    change("if(d.abort_frame&&inframe){", r"""// The second camera omits one entire VS/HREF epoch. Paired IDs
            // advance one less time than physical scene addresses thereafter.
            const unsigned scene=(current+(gap&&current>=2))%5;
            need(!d.abort_frame||inframe,"stray cancellation");
            if(d.abort_frame&&inframe){
                owned=d.rootp->tb_dvp_v11__DOT__engine__DOT__vision__DOT__cam_open||
                      d.rootp->tb_dvp_v11__DOT__engine__DOT__vision__DOT__awaiting_rect_sof||
                      d.rootp->tb_dvp_v11__DOT__engine__DOT__vision__DOT__frame_admit_busy;
                need(gap ? !d.o_rate&&!d.o_permit :
                     d.o_rate&&d.o_permit&&owned==unsigned(damage_row>0),"cancellation source");
                need(d.rootp->tb_dvp_v11__DOT__engine__DOT__outq__DOT__id==fault,"wrong queue owner");
                std::fprintf(stderr,"CANCEL %llu %u %u %u %u\n",(unsigned long long)d.o_mono_time,
                             unsigned(d.o_rate),unsigned(d.o_permit),owned,
                             unsigned(d.rootp->tb_dvp_v11__DOT__engine__DOT__outq__DOT__index));""")
    change("accepted==damage_row*W", "accepted==(gap?N:damage_row*W)")
    change("(current%5)*N+accepted", "scene*N+accepted")
    change("(current%5)*N+seen", "scene*N+seen")
    change("        if(d.rstn){", r"""        if(pre&&ticks>START){
            need(!d.o_tx_en&&!d.o_ok&&!d.o_published&&!d.o_live,"pre-reset publication");
        }
        if(!pre&&d.rstn){""")
    change('need(std::putchar(d.o_octet)!=EOF,"output");', r"""if(octets==58)ordinal=unsigned(d.o_octet)<<8;
                    if(octets==59)ordinal|=unsigned(d.o_octet);
                    if(octets==78)need((d.o_octet&1)==unsigned(ordinal==1066),"terminal flag");
                    need(std::putchar(d.o_octet)!=EOF,"output");""")
    change("if(packets%1067==0)", "if(ordinal==1066)")
    change("packets/1067,", "++tails,")
    change("done>=target&&packets>=done*1067", "done>=target&&tails==done")
    change("d.drop_count==(damage_row?abort_count:0)", "d.drop_count==owned")
    change("d.o_lost==WARM+abort_count && d.o_faults==(damage?9:1)",
           "d.o_lost==WARM+abort_count+(gap?4:0) && d.o_faults==(gap?5:(damage?9:1))")
    change("packets<firstInvalid+1067", "tails==done && packets<firstInvalid+1067*(1+abort_count)")
    check(b"context.threads(1)" in body and body.count(b"make_unique<Vtb_dvp_v11>") == 1 and
          b"PERIOD=LINE*492" in body and b"gap<2304u" in body, "changed digital clocks")
    return body

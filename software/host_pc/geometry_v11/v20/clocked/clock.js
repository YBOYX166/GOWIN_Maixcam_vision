// The schedule never sees ACKs, counts or score thresholds. Timestamp
// units are milliseconds on the host and 27 MHz ticks on the instrument.
function clockPlan(){
  let next=null;
  return function(complete,delta,continuous){
    if(!Number.isFinite(complete))throw Error('缺少整帧时刻');
    const step=Number(delta)/27000;
    if(!continuous || next===null || !(step>=12 && step<=50)){
      next=complete+16;
      return complete;
    }
    const lead=Math.min(21,step*.80);
    const goal=complete+lead;
    // Follow the capture oscillator, correcting receive drift slowly.
    const predicted=next+step;
    next=predicted+Math.max(-.45,Math.min(.45,.10*(goal-predicted)));
    // Any accumulated debt expires immediately. An early packet cannot
    // push presentation beyond one period plus the next refresh.
    next=Math.max(complete,Math.min(next,complete+Math.min(25,step)));
    return next;
  };
}

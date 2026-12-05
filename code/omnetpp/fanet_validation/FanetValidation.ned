// Packet-level validation of the FANET reachability abstraction used in the
// article: base + K UAVs, IEEE 802.11 ad hoc, AODV, free-space propagation
// with the article's link budget (20 dBm, -90 dBm sensitivity, 2.4 GHz).
// Run with OMNeT++ 6.4.0 and INET 4.7.0 (the type paths below exist from INET 4.4).

import inet.networklayer.configurator.ipv4.Ipv4NetworkConfigurator;
import inet.node.aodv.AodvRouter;
import inet.physicallayer.wireless.ieee80211.packetlevel.Ieee80211ScalarRadioMedium;
import inet.visualizer.canvas.integrated.IntegratedCanvasVisualizer;

network FanetValidation
{
    parameters:
        int numUav = default(4);
        @display("bgb=10500,10500;bgg=1000,1,grey95");
    submodules:
        visualizer: IntegratedCanvasVisualizer {
            @display("p=-400,100");
        }
        configurator: Ipv4NetworkConfigurator {
            @display("p=-400,300");
        }
        radioMedium: Ieee80211ScalarRadioMedium {
            @display("p=-400,500");
        }
        base: AodvRouter {
            @display("i=device/antennatower");
        }
        uav[numUav]: AodvRouter {
            @display("i=misc/drone");
        }
}

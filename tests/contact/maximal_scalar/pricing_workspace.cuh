#pragma once

struct PricingWorkspace {
    static constexpr int columns = 64;
    double loss[Groups][columns];
    double value[Groups][Width];
    int row[Groups][Width];
    int request[Groups], completed[Groups];
};

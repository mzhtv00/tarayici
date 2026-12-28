import { networkInterfaces } from 'node:os'

const privateAddress = /^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)/
const rank = name => /wi-?fi|wireless|wlan/i.test(name) ? 0 : /ethernet/i.test(name) ? 1 : 2
export const lanAddress = Object.entries(networkInterfaces())
  .filter(([name]) => !/vmware|virtual|hyper-v|wsl|vpn|loopback|docker|vEthernet/i.test(name))
  .sort(([a], [b]) => rank(a) - rank(b))
  .flatMap(([, addresses]) => addresses ?? [])
  .find(entry => entry.family === 'IPv4' && !entry.internal && privateAddress.test(entry.address))?.address
